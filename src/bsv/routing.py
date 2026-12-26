import numpy as np

from sklearn.metrics import precision_recall_curve
from .data import DataError


BUDGETS = (0, 10, 20, 30, 40, 60, 100)


def probabilities(values):

    p = np.asarray(values, dtype=float)

    if (
        p.ndim != 1
        or not len(p)
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise DataError("Invalid probabilities")

    return p


def choose_tau(y, p):

    p = probabilities(p)
    y = np.asarray(y)

    if y.shape != p.shape or set(np.unique(y)) != {0, 1}:
        raise DataError(
            "F1 threshold requires both binary classes"
        )

    precision, recall, thresholds = precision_recall_curve(
        y, p
    )

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1 = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0
    )

    # Deterministic tie-breaking:
    # select smallest threshold with maximum F1.

    index = np.flatnonzero(
        np.isclose(
            f1,
            f1.max(),
            rtol=0,
            atol=1e-12
        )
    )[0]

    return float(thresholds[index]), float(f1[index])


def route_mask(
    p,
    ids,
    tau,
    budget,
    method="uncertainty",
    seed=42
):

    p = probabilities(p)
    ids = np.asarray(ids, dtype=str)

    if ids.shape != p.shape or len(set(ids)) != len(ids):
        raise DataError("Invalid response IDs")

    if budget not in BUDGETS or not 0 <= tau <= 1:
        raise DataError("Invalid budget or threshold")

    if method == "uncertainty":

        uncertainty = np.abs(p - tau)

        order = np.lexsort(
            (ids, uncertainty)
        )

    elif method == "entropy":

        q = np.clip(p, 1e-12, 1 - 1e-12)

        entropy = -(
            q * np.log(q)
            + (1 - q) * np.log1p(-q)
        )

        order = np.lexsort(
            (ids, -entropy)
        )

    elif method == "random":

        stable = np.argsort(ids)

        order = np.random.default_rng(
            seed
        ).permutation(stable)

    else:

        raise DataError(
            f"Unknown router: {method}"
        )

    # Exact number of selected responses.

    count = len(p) * budget // 100

    mask = np.zeros(
        len(p),
        dtype=bool
    )

    mask[order[:count]] = True

    return mask


def combine_scores(p, fused, routed):
    p = probabilities(p)
    fused = optional_probabilities(fused)

    routed = np.asarray(routed, dtype=bool)

    if p.shape != fused.shape or p.shape != routed.shape:
        raise DataError("Score or routing shape mismatch")

    return np.where(routed, fused, p)


def online_cutoffs(policy_val_p, tau):

    uncertainty = np.abs(
        probabilities(policy_val_p) - tau
    )

    return {

        str(budget): (

            None

            if budget in (0, 100)

            else float(
                np.percentile(
                    uncertainty,
                    budget
                )
            )

        )

        for budget in BUDGETS
    }


def route_one(p, tau, budget, cutoffs):

    p = probabilities([p])[0]

    if budget not in BUDGETS:
        raise DataError("Invalid budget")

    if budget == 0:
        return False

    if budget == 100:
        return True

    return bool(
        abs(p - tau) <= cutoffs[str(budget)]
    )

def optional_probabilities(values):
    p = np.asarray(values, dtype=float)

    if (
        p.ndim != 1
        or not len(p)
        or np.isinf(p).any()
        or ((p < 0) | (p > 1)).any()
    ):
        raise DataError(
            "Expected probabilities or unavailable NaN"
        )

    return p