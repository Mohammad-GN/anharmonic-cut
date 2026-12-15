"""Wegner canonical CUT generator: eta_W(l) = [H_d(l), H_nd(l)]."""

from __future__ import annotations

from anharmonic_cut.algebra import BosonicMonomial, CommutatorEngine, OperatorExpression
from anharmonic_cut.generators.base import Generator


class WegnerGenerator(Generator):
    """Wegner's canonical generator eta_W(l) = [H_d(l), H(l)] = [H_d(l), H_nd(l)].

    Mathematical conventions:
    - H_d(l) is the Fock-diagonal part of H(l) (monomials with m == n).
    - H_nd(l) is the off-diagonal part of H(l) (monomials with m != n).
    - Because H_d† = H_d and H_nd† = H_nd, eta_W† = [H_nd, H_d] = -eta_W is
      strictly anti-Hermitian.
    - Unlike MKU and Reduced generators, eta_W(l) is quadratic (bilinear) in the
      Hamiltonian coefficients h_i(l), so the resulting flow equation
      dH/dl = [[H_d, H_nd], H] is cubic (trilinear) in h(l).
    - Like ReducedGenerator, Wegner's generator does NOT preserve band width
      |m - n| <= 4 (even on the bare quartic Hamiltonian H(0), [eta_W, H]
      produces band-6 and band-8 monomials).

    Intermediate generator truncation conventions (``truncate_generator``):
    - ``truncate_generator=True`` (default): After computing eta_W = [H_d, H_nd],
      any anti-Hermitian monomial in eta_W failing the active TruncationScheme's
      ``keep_term`` criterion is discarded BEFORE computing [eta_W, H]. This keeps
      eta_W inside the same truncated operator space as H and preserves
      anti-Hermiticity whenever the truncation is adjoint-symmetric.
    - ``truncate_generator=False``: Retains ALL monomials produced by [H_d, H_nd]
      (for example, degree-6 intermediates generated from degree-4 H) and applies
      truncation only to the final flow commutator [eta_W, H].
    """

    def __init__(
        self,
        truncate_generator: bool = True,
        commutator_engine: CommutatorEngine | None = None,
    ) -> None:
        if not isinstance(truncate_generator, bool):
            raise TypeError(
                f"truncate_generator must be a bool, got {type(truncate_generator).__name__}."
            )
        self._truncate_generator = truncate_generator
        self._commutator = (
            commutator_engine if commutator_engine is not None else CommutatorEngine()
        )

    @property
    def truncate_generator(self) -> bool:
        return self._truncate_generator

    @property
    def commutator_engine(self) -> CommutatorEngine:
        return self._commutator

    @property
    def name(self) -> str:
        mode = "truncated_eta" if self._truncate_generator else "full_eta"
        return f"Wegner({mode})"

    @property
    def is_linear(self) -> bool:
        return False

    def contributes(self, monomial: BosonicMonomial, order: int | None = None) -> bool:
        """Off-diagonal monomials (m != n) enter H_nd and drive eta_W = [H_d, H_nd]."""
        return not monomial.is_diagonal

    def apply(self, expr: OperatorExpression, order: int | None = None) -> OperatorExpression:
        """Compute exact eta_W[expr] = [expr.diagonal_part(), expr.off_diagonal_part()]."""
        if not isinstance(expr, OperatorExpression):
            raise TypeError(f"Expected OperatorExpression, got {type(expr).__name__}.")
        h_diag = expr.diagonal_part()
        h_off = expr.off_diagonal_part()
        if h_diag.is_zero or h_off.is_zero:
            return OperatorExpression.zero()
        return self._commutator.commutator(h_diag, h_off)
