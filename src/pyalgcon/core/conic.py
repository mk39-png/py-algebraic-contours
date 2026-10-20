"""
Conic class
"""
import logging
from enum import Enum

import numpy as np

from pyalgcon.core.bivariate_quadratic_function import \
    formatted_bivariate_quadratic_mapping
from pyalgcon.core.common import (Matrix2x2f, Matrix3x2f, Matrix5x6f,
                                  Matrix6xNi, PlanarPoint1d, Vector1D,
                                  Vector3f, Vector5f)
from pyalgcon.core.interval import Interval
from pyalgcon.core.polynomial_function import \
    compute_polynomial_mapping_product
from pyalgcon.core.rational_function import RationalFunction

logger: logging.Logger = logging.getLogger(__name__)


class ConicType(Enum):
    """ 
    Conic categorizations
    """

    ELLIPSE = 1
    HYPERBOLA = 2
    PARABOLA = 3
    PARALLEL_LINES = 4
    INTERSECTING_LINES = 5
    LINE = 6
    POINT = 7
    EMPTY = 8
    PLANE = 9
    ERROR = 10
    UNKNOWN = 11


class Conic(RationalFunction):
    """
    Explicit representation of a conic segment.
    """

    # ************
    # Constructors
    # ************
    __slots__ = ("_type", )

    def __init__(self,
                 _type=ConicType.UNKNOWN,
                 numerator_coeffs: Matrix3x2f | None = None,
                 denominator_coeffs: Vector3f | None = None,
                 domain: Interval | None = None) -> None:
        """
        Constructor for Conic class with  degree = 2 and dimension = 2.

        :param _type: conic categorization
        :param numerator_coeffs: coefficients of the numerator polynomial. shape (3, 2)
        :param denominator_coeffs: coefficients of the denominator polynomial. shape (3, ) 
        :param domain: domain interval for the mapping
        """
        self._type: ConicType = _type
        super().__init__(2, 2, numerator_coeffs, denominator_coeffs, domain)
        assert self._is_valid()

    # ******
    # PUBLIC
    # ******
    @property
    def type(self) -> ConicType:
        """
        Get the type (e.g. hyperbola, line, etc.) of the conic.

        :return: type identifier
        """
        return self._type

    def split_at_knot_conic(self, knot: float) -> tuple["Conic", "Conic"]:
        """
        Split the Conic into two Conic at some knotin the domain.

        :param knot: [in] point in the domain to split the conic at
        :return lower_segment: conic with lower domain
        :return upper_segment: conic with upper domain
        """
        #  Build lower segment
        t0: float = self.domain.lower_bound
        assert t0 <= knot
        lower_domain = Interval(t0, knot)
        lower_segment = Conic(numerator_coeffs=self.numerator_coeffs,
                              denominator_coeffs=self.denominator_coeffs,
                              domain=lower_domain)

        # Build upper segment
        t1: float = self.domain.upper_bound
        assert knot <= t1
        upper_domain = Interval(knot, t1)
        upper_segment = Conic(numerator_coeffs=self.numerator_coeffs,
                              denominator_coeffs=self.denominator_coeffs,
                              domain=upper_domain)

        return lower_segment, upper_segment

    def transform(self, rotation: Matrix2x2f, translation: PlanarPoint1d) -> None:
        """
        Performs rotation and translation on the conic.
        Updates :attr:`_numerator_coeffs` in place.

        :param rotation: rotation :math:`U` in standard form
        :param translation: translation :math:`r_0` in standard form.

        """
        assert rotation.shape == (2, 2)
        assert translation.shape == (2, )
        assert translation.ndim == 1

        # (3, 2) @ (2, 2) + (3, 1) @ (1, 2)
        P_rot_coeffs: Matrix3x2f = (self._numerator_coeffs @ rotation +
                                    (self._denominator_coeffs.reshape(3, 1) @
                                     translation.reshape(1, 2)))

        assert P_rot_coeffs.shape == (3, 2)
        self._numerator_coeffs = P_rot_coeffs

    def pullback_quadratic_function(self,
                                    dimension: int,
                                    F_coeffs_ref: Vector1D | Matrix6xNi) -> RationalFunction:
        """
        Compute the pulled back rational function numerator.
        """
        F_coeffs: Matrix6xNi = F_coeffs_ref.reshape((6, dimension))
        assert F_coeffs.shape == (6, dimension)
        assert F_coeffs.dtype == np.float64

        # NOTE: must include this statement or else logger will run method despite logging level
        if __debug__:
            logger.debug("Pulling back conic by quadratic function %s",
                         formatted_bivariate_quadratic_mapping(dimension, F_coeffs))

        # Separate the individual polynomial coefficients from the rational function
        P_coeffs: Matrix3x2f = self._numerator_coeffs
        u_coeffs: Vector3f = P_coeffs[:, 0]
        v_coeffs: Vector3f = P_coeffs[:, 1]
        Q_coeffs: Vector3f = self._denominator_coeffs

        # Asserting to make sure we are getting the shape we want.
        assert u_coeffs.shape == (3, )
        assert v_coeffs.shape == (3, )
        assert Q_coeffs.shape == (3, )

        if __debug__:
            logger.debug("u function before pullback: (%s)/(%s)",
                         u_coeffs, Q_coeffs)
            logger.debug("v function before pullback: (%s)/(%s)",
                         v_coeffs, Q_coeffs)

        # Compute (homogenized) polynomial coefficients for the quadratic terms
        QQ_coeffs: Vector5f
        Qu_coeffs: Vector5f
        Qv_coeffs: Vector5f
        uv_coeffs: Vector5f
        uu_coeffs: Vector5f
        vv_coeffs: Vector5f
        QQ_coeffs = compute_polynomial_mapping_product(
            2, 2, Q_coeffs, Q_coeffs)
        Qu_coeffs = compute_polynomial_mapping_product(
            2, 2, Q_coeffs, u_coeffs)
        Qv_coeffs = compute_polynomial_mapping_product(
            2, 2, Q_coeffs, v_coeffs)
        uv_coeffs = compute_polynomial_mapping_product(
            2, 2, u_coeffs, v_coeffs)
        uu_coeffs = compute_polynomial_mapping_product(
            2, 2, u_coeffs, u_coeffs)
        vv_coeffs = compute_polynomial_mapping_product(
            2, 2, v_coeffs, v_coeffs)

        # Combine quadratic monomial functions into a matrix
        monomial_coeffs: Matrix5x6f = np.column_stack([QQ_coeffs,
                                                       Qu_coeffs,
                                                       Qv_coeffs,
                                                       uv_coeffs,
                                                       uu_coeffs,
                                                       vv_coeffs])
        assert monomial_coeffs.shape == (5, 6)

        if __debug__:
            logger.debug("Monomial coefficients matrix:\n%s", monomial_coeffs)
            logger.debug("Quadratic coefficient matrix:\n%s", F_coeffs)

        # Compute the pulled back rational function numerator
        pullback_coeffs = monomial_coeffs @ F_coeffs
        assert pullback_coeffs.shape == (5, dimension)

        if __debug__:
            logger.debug("Pullback numerator: %s", pullback_coeffs)
            logger.debug("Pullback denominator: %s", QQ_coeffs)

        # XXX: domain() is in the C++. Meanwhile, Python code here uses self.m_domain...
        # may cause problems.
        # XXX: specifically, just be wary of the getter that's used in the C++ code.
        # NOTE: below RationalFunction is made from interval
        pullback_function = RationalFunction(
            4, dimension, pullback_coeffs, QQ_coeffs, self.domain)

        # Redundant checks just to be extra safe
        assert pullback_function.degree == 4
        assert pullback_function.dimension == dimension
        return pullback_function
