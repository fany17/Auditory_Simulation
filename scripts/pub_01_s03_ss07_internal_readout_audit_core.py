"""Independent D38 saved-moment audit; never fits a scientific model."""
from collections import Counter
import math
import numpy as np


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def aggregate(records, columns):
    """Canonical raw record moments -> equal-person TRAIN population moments.

    A record has subject, n, sx, gram (full or explicit lower), xy, sy, yy,
    xmin/xmax and ymin/ymax. Its response is physical y-C for one seed.
    The adapter must verify exact TRAIN IDs before calling this function.
    """
    columns = np.asarray(columns, dtype=np.int64)
    require(len(columns) == len(set(columns.tolist())), "unique feature columns")
    people = Counter()
    for row in records:
        require(int(row["n"]) > 0, "positive record support")
        people[row["subject"]] += int(row["n"])
    require(bool(people), "nonempty actual TRAIN")
    d = len(columns)
    sx, gram, xy = np.zeros(d), np.zeros((d, d)), np.zeros(d)
    sy = yy = mass = 0.0
    xmin, xmax = np.full(d, np.inf), np.full(d, -np.inf)
    ymin, ymax = math.inf, -math.inf
    for row in records:
        weight = 1.0 / (len(people) * people[row["subject"]])
        g = np.asarray(row["gram"], dtype=np.float64)
        if row["triangle"] == "lower":
            g = np.tril(g) + np.tril(g, -1).T
        else:
            require(row["triangle"] == "full", "explicit Gram representation")
            require(np.allclose(g, g.T, atol=1e-10, rtol=1e-12), "symmetric full Gram")
        sx += weight * np.asarray(row["sx"])[columns]
        gram += weight * g[np.ix_(columns, columns)]
        xy += weight * np.asarray(row["xy"]).reshape(-1)[columns]
        sy += weight * float(np.asarray(row["sy"]).item())
        yy += weight * float(np.asarray(row["yy"]).item())
        mass += weight * int(row["n"])
        xmin = np.minimum(xmin, np.asarray(row["xmin"])[columns])
        xmax = np.maximum(xmax, np.asarray(row["xmax"])[columns])
        ymin = min(ymin, float(np.asarray(row["ymin"]).item()))
        ymax = max(ymax, float(np.asarray(row["ymax"]).item()))
    require(abs(mass - 1.0) <= 3e-14, "unit equal-person mass")
    covariance = gram - np.outer(sx, sx)
    covariance = (covariance + covariance.T) * 0.5
    constant = xmin == xmax
    variance = np.diag(covariance).copy()
    require(np.isfinite(covariance).all() and np.all(variance[~constant] > 0),
            "finite positive nonconstant variance")
    xs = np.sqrt(np.where(constant, 1.0, variance))
    yconstant = ymin == ymax
    yvariance = yy - sy * sy
    require(yconstant or yvariance > 0, "positive response variance")
    ys = 1.0 if yconstant else math.sqrt(yvariance)
    covariance[constant, :] = 0.0
    covariance[:, constant] = 0.0
    scaled = covariance / np.outer(xs, xs)
    rhs = (xy - sx * sy) / (xs * ys)
    rhs[constant] = 0.0
    if yconstant:
        rhs[:] = 0.0
    require(np.isfinite(rhs).all() and math.isfinite(sy) and math.isfinite(ys),
            "finite normalized response moments")
    return dict(xmean=sx, xscale=xs, ymean=sy, yscale=ys,
                constant_features=constant, constant_response=yconstant,
                scaled=scaled, rhs=rhs, person_points=dict(people), mass=mass)


def equation(stats, beta, intercept, alpha):
    """Check the stored physical coefficients; no solve/eigendecomposition."""
    beta = np.asarray(beta, dtype=np.float64)
    if beta.ndim == 1:
        beta = beta[:, None]
    alpha = np.asarray(alpha, dtype=np.float64).reshape(-1)
    intercept = np.asarray(intercept, dtype=np.float64).reshape(-1)
    require(beta.shape == (len(stats["xmean"]), len(alpha)), "coefficient dimensions")
    require(np.isfinite(beta).all() and np.isfinite(intercept).all() and
            np.isfinite(alpha).all() and np.all(alpha > 0), "finite saved solution")
    z = beta * stats["xscale"][:, None] / stats["yscale"]
    error = stats["scaled"] @ z + z * alpha - stats["rhs"][:, None]
    intercept_error = intercept - (stats["ymean"] - stats["xmean"] @ beta)
    require(np.all(beta[stats["constant_features"]] == 0), "constant columns absent")
    if stats["constant_response"]:
        require(np.all(beta == 0), "constant response has zero slope")
    return dict(normal_equation_max_abs=float(np.max(np.abs(error))),
                normalized_rhs_max_abs=float(np.max(np.abs(stats["rhs"]))),
                intercept_max_abs=float(np.max(np.abs(intercept_error))))


def synthetic():
    rng = np.random.default_rng(3801)
    records, xs, ys, subjects = [], [], [], []
    for subject, count in [("a", 7), ("a", 11), ("b", 5), ("c", 13)]:
        x = rng.normal(size=(count, 5)); x[:, 4] = 2.0
        y = x[:, 0] * 0.7 - x[:, 2] * 0.2 + rng.normal(size=count) * 0.1 + 0.3
        records.append(dict(subject=subject, n=count, sx=x.sum(0), gram=np.tril(x.T @ x),
                            triangle="lower", xy=x.T @ y, sy=y.sum(), yy=y @ y,
                            xmin=x.min(0), xmax=x.max(0), ymin=y.min(), ymax=y.max()))
        xs.append(x); ys.append(y); subjects += [subject] * count
    x, y = np.concatenate(xs), np.concatenate(ys)
    per_person = Counter(subjects)
    weights = np.array([1.0 / (len(per_person) * per_person[s]) for s in subjects])
    errors = []
    for columns in ([0, 1], [0, 1, 4], [2, 3], [0, 1, 2, 3, 4]):
        stats = aggregate(records, columns)
        xx = x[:, columns]
        mean = weights @ xx
        const = np.ptp(xx, axis=0) == 0
        scale = np.sqrt(np.where(const, 1.0, weights @ ((xx - mean) ** 2)))
        errors += [np.max(np.abs(mean - stats["xmean"])), np.max(np.abs(scale - stats["xscale"]))]
        normalized = (xx - mean) / scale; normalized[:, const] = 0.0
        # Independent weighted augmented least squares, synthetic data only.
        for alpha in [1e-6, 0.1, 100.0]:
            matrix = np.vstack([np.sqrt(weights)[:, None] * normalized,
                                math.sqrt(alpha) * np.eye(len(columns))])
            target = np.r_[np.sqrt(weights) * (y - weights @ y), np.zeros(len(columns))]
            coefficients = np.linalg.lstsq(matrix, target, rcond=None)[0] / scale
            coefficients[const] = 0.0
            intercept = weights @ y - mean @ coefficients
            checked = equation(stats, coefficients, [intercept], [alpha])
            errors += [checked["normal_equation_max_abs"], checked["intercept_max_abs"]]
    require(max(errors) < 2e-9, "synthetic direct-weighted and augmented-LS agreement")
    changed = dict(records[0]); changed["n"] = 0
    rejected = False
    try:
        aggregate([changed], [0, 1])
    except AssertionError:
        rejected = True
    require(rejected, "zero support rejected")
    return dict(passed=True, max_abs=float(max(errors)), cases=12,
                real_arrays=0, expert_NN=0, real_fits=0, synthetic_LS_vectors=12)
