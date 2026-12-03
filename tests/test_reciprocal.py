
import numpy as np
from netrics_fast import dyadic_regression

def test_reciprocal_duplication_preserves_dyadic_variance():
    rng = np.random.default_rng(37)
    i, j = np.triu_indices(20, 1)
    x = rng.normal(size=len(i))
    y = x + rng.normal(size=20)[i] + rng.normal(size=len(i))
    for cov in ("DR", "DR_bc"):
        base = dyadic_regression(y, x, i, j, cov=cov, silent=True)
        rows = rng.permutation(2*len(i))
        args = [v[rows] for v in (np.tile(y,2), np.tile(x,2), np.r_[i,j], np.r_[j,i])]
        dup = dyadic_regression(*args, directed=True, cov=cov, chunk_size=7, silent=True)
        np.testing.assert_allclose(dup["vcov"], base["vcov"])
