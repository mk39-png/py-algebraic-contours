import numpy as np
import numpy.testing as npt

from pyalgcon.core.common import Matrix36x36f
from pyalgcon.quadratic_spline_surface.compute_local_twelve_split_hessian import get_S_weighted


def test_get_S_weighted() -> None:
    A = 1
    S_test: Matrix36x36f = get_S_weighted(A)

    def get_S_weighted_control(A: float) -> Matrix36x36f:
        S: Matrix36x36f = np.zeros(shape=(36, 36), dtype=np.float64)

        for i in range(36):
            if (i % 3) == 0:
                S[i, i] = 2 * A
            else:
                S[i, i] = A
        for i in range(18):
            S[i, i] = S[i, i] / 24
        for i in range(18, 36):
            S[i, i] = S[i, i] / 8

        return S

    S_control = get_S_weighted_control(A)

    npt.assert_allclose(S_control, S_test)
