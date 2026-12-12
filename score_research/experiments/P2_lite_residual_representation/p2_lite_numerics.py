"""P2-lite numerical routines mirrored from the formal P2 EOF and metrics modules."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


def area_weights(latitude, longitude):
    weights = np.cos(np.deg2rad(np.asarray(latitude, dtype=float)))
    weights[abs(weights) <= 1e-12] = 0
    if np.any(weights < 0):
        raise ValueError("Invalid latitude")
    return np.broadcast_to(weights[:, None], (len(latitude), len(longitude))).copy()


@dataclass
class EOF:
    mean: np.ndarray
    weights: np.ndarray
    support: np.ndarray
    basis: np.ndarray
    singular: np.ndarray
    energy: float
    diagnostics: np.ndarray

    @classmethod
    def fit(cls, data, weights, masks=None, chunk=8192):
        data = np.asarray(data)
        if data.ndim < 2 or data.shape[1:] != weights.shape or len(data) < 2:
            raise ValueError("EOF needs at least two aligned training fields")
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Area weights must be finite and nonnegative")
        flat = data.reshape(len(data), -1)
        valid = np.isfinite(flat).all(axis=0)
        if masks is not None:
            if masks.shape != data.shape:
                raise ValueError("Training masks differ in shape")
            valid &= masks.reshape(flat.shape).all(axis=0)
        use = valid & (weights.ravel() > 0)
        indices = np.flatnonzero(use)
        if not len(indices):
            raise ValueError("No training-common positive-area grid cells")
        mean = np.full(weights.size, np.nan)
        mean[valid] = flat[:, valid].mean(axis=0, dtype=np.float64)
        square_root = np.sqrt(weights.ravel()[indices])
        gram = np.zeros((len(data), len(data)))

        def chunks():
            for start in range(0, len(indices), chunk):
                sl = slice(start, start + chunk)
                idx = indices[sl]
                yield sl, (flat[:, idx] - mean[idx]) * square_root[sl]

        for _, x in chunks():
            gram += x @ x.T
        ev, vectors = eigh(gram)
        ev, vectors = ev[::-1], vectors[:, ::-1]
        tolerance = np.finfo(float).eps * max(len(data), len(indices)) * max(0, ev[0])
        rank = min(len(data) - 1, int((ev > tolerance).sum()))
        singular = np.sqrt(ev[:rank])
        basis = np.empty((rank, len(indices)), dtype=np.float64)
        projected = vectors[:, :rank] / singular[None, :]
        for sl, x in chunks():
            basis[:, sl] = projected.T @ x
        orth_error = np.max(abs(basis @ basis.T - np.eye(rank)), initial=0.0)
        expected = max(0.0, np.trace(gram) - np.sum(singular ** 2))
        ranks = sorted({0, rank // 2, rank})
        errors = dict.fromkeys(ranks, 0.0)
        coefficients = vectors[:, :rank] * singular
        for sl, x in chunks():
            for k in ranks:
                errors[k] += float(np.sum((x - coefficients[:, :k] @ basis[:k, sl]) ** 2))
        actual = errors[rank]
        exact = [max(0.0, np.trace(gram) - np.sum(singular[:k] ** 2)) for k in ranks]
        error_bound = 1e-8 * max(np.trace(gram), np.finfo(float).tiny)
        if orth_error > 1e-5 or np.max(abs(np.array(list(errors.values())) - exact)) > error_bound:
            raise ArithmeticError("EOF orthogonality or full-rank training energy check failed")
        return cls(mean.reshape(weights.shape), weights, use.reshape(weights.shape), basis,
                   singular, float(np.trace(gram)), np.array([orth_error, expected, actual, tolerance]))

    def encode(self, field, rank, valid_mask=None):
        if np.shape(field) != self.mean.shape or not 0 <= rank <= len(self.singular):
            raise ValueError("Field or latent dimension incompatible with EOF")
        x = np.asarray(field)[self.support]
        valid = np.isfinite(x)
        if valid_mask is not None:
            valid &= np.asarray(valid_mask, dtype=bool)[self.support]
        if not rank:
            return np.empty(0)
        if valid.sum() < rank:
            raise ValueError("Insufficient observed cells for requested rank")
        centered = (x[valid] - self.mean[self.support][valid]) * np.sqrt(self.weights[self.support][valid])
        if valid.all():
            return self.basis[:rank] @ centered
        coefficients, _, actual, _ = np.linalg.lstsq(self.basis[:rank, valid].T, centered, rcond=None)
        if actual != rank:
            raise ValueError("Observed-cell EOF projection is rank deficient")
        return coefficients

    def decode(self, latent):
        z = np.asarray(latent)
        if z.ndim != 1 or len(z) > len(self.singular):
            raise ValueError("Invalid latent coefficients")
        out = self.mean.copy()
        if len(z):
            out[self.support] += (z @ self.basis[:len(z)]) / np.sqrt(self.weights[self.support])
        return out

    def save(self, path, latitude, longitude):
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, mean=self.mean, weights=self.weights, support=self.support,
                 basis=self.basis, singular=self.singular, energy=self.energy, diagnostics=self.diagnostics,
                 latitude=latitude, longitude=longitude)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as ds:
            return cls(*(ds[n] for n in ("mean", "weights", "support", "basis", "singular", "energy", "diagnostics")))


TARGETS = ("direct", "persistence", "residual")


def fields(sample):
    reference = sample["reference"].astype("float64")
    forecast = sample["forecast"].astype("float64")
    initial = sample["initial_state"].astype("float64")
    return dict(direct=reference, persistence=reference - initial, residual=reference - forecast)


def top(field, mask, fraction):
    indices = np.flatnonzero(mask)
    rank = np.argsort(-abs(field.ravel()[indices]), kind="stable")
    selected = np.zeros(field.size, dtype=bool)
    selected[indices[rank[:int(np.ceil(len(indices) * fraction))]]] = True
    return selected.reshape(field.shape)


def ratio(num, den, floor=0):
    return float(num / den) if den > floor else np.nan


def moments(truth, estimate, mask, weights):
    a, b, w = truth[mask], estimate[mask], weights[mask]
    den = w.sum()
    if not den:
        return dict(rmse=np.nan, mae=np.nan, bias=np.nan, correlation=np.nan, n=len(a), weight_sum=den)
    delta = b - a
    ac, bc = a - np.average(a, weights=w), b - np.average(b, weights=w)
    cov = np.sum(w * ac * bc)
    corr = ratio(cov, np.sqrt(np.sum(w * ac ** 2) * np.sum(w * bc ** 2)))
    return dict(rmse=np.sqrt(np.average(delta ** 2, weights=w)), mae=np.average(abs(delta), weights=w),
                bias=np.average(delta, weights=w), correlation=np.clip(corr, -1, 1), n=len(a), weight_sum=den)
