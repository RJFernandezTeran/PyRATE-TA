"""Literature references and the "please cite" notice.

Two mechanisms, both going through the ``pyrate`` logger rather than ``print``
(the console entry points are the exception; see :func:`print_citations`):

* :func:`citation_notice` -- the start-up banner listing what to cite when
  results obtained with PyRATE-TA are published.
* :func:`cite` -- the per-method citation a routine records when it finishes,
  so the formalism actually used is traceable. It goes to the *debug* log: the
  start-up banner already says what to cite, and a reference printed in the
  middle of every fit only buries the result. Each key is recorded once per
  session in any case.

Every entry was checked against Crossref. The forthcoming PyRATE-TA / PyMORGAN paper
is listed with its DOI missing on purpose -- an invented DOI is worse than a
visible gap -- and must be completed when it appears.
"""

from __future__ import annotations

from dataclasses import dataclass

from .log import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Reference:
    """One literature reference.

    Attributes
    ----------
    key : str
        Short identifier used by :func:`cite`.
    citation : str
        Human-readable citation, author-year style.
    doi : str or None
        DOI, or ``None`` while a paper is still unpublished.
    what : str
        What in PyRATE-TA this reference covers, so a log line explains itself.
    """

    key: str
    citation: str
    doi: str | None
    what: str

    def __str__(self) -> str:
        tail = f" DOI: {self.doi}" if self.doi else " (manuscript in preparation)"
        return f"{self.citation}{tail}"


REFERENCES: dict[str, Reference] = {
    "pyrate_ta": Reference(
        key="pyrate_ta",
        citation=(
            "R. J. Fernandez-Teran, 'PyRATE-TA: Rate Analysis & Target-model Engine for Transient Absorption' "
            "and 'PyMORGAN'."
        ),
        doi=None,
        what="the software itself",
    ),
    "chameleon2022": Reference(
        key="chameleon2022",
        citation=(
            "R. J. Fernandez-Teran, E. Sucre-Rosales, L. Echevarria, F. E. Hernandez, "
            "'A Sweet Introduction to the Mathematical Analysis of Time-Resolved Spectra "
            "and Complex Kinetic Mechanisms: The Chameleon Reaction Revisited', "
            "J. Chem. Educ. 2022, 99, 2327-2337."
        ),
        doi="10.1021/acs.jchemed.2c00104",
        what="the analysis framework PyRATE-TA implements",
    ),
    "vanstokkum2004": Reference(
        key="vanstokkum2004",
        citation=(
            "I. H. M. van Stokkum, D. S. Larsen, R. van Grondelle, "
            "'Global and target analysis of time-resolved spectra', "
            "Biochim. Biophys. Acta Bioenerg. 2004, 1657, 82-104."
        ),
        doi="10.1016/j.bbabio.2004.04.011",
        what="global and target analysis, and the variable-projection formalism",
    ),
    "berberansantos1990": Reference(
        key="berberansantos1990",
        citation=(
            "M. N. Berberan-Santos, J. M. G. Martinho, "
            "'The integration of kinetic rate equations by matrix methods', "
            "J. Chem. Educ. 1990, 67, 375."
        ),
        doi="10.1021/ed067p375",
        what="the eigenvector solution of coupled first-order systems",
    ),
    "kovalenko1999": Reference(
        key="kovalenko1999",
        citation=(
            "S. A. Kovalenko, A. L. Dobryakov, J. Ruthmann, N. P. Ernsting, "
            "'Femtosecond spectroscopy of condensed phases with chirped supercontinuum "
            "probing', Phys. Rev. A 1999, 59, 2369-2384."
        ),
        doi="10.1103/PhysRevA.59.2369",
        what="the Gaussian-and-derivatives description of the coherent artefact",
    ),
    "optimus2015": Reference(
        key="optimus2015",
        citation=(
            "C. Slavov, H. Hartmann, J. Wachtveitl, "
            "'Implementation and Evaluation of Data Analysis Strategies for Time-Resolved Optical Spectroscopy', "
            "Anal. Chem. 2015, 87, 2328-2336."
        ),
        doi="10.1021/ac504348h",
        what="Lifetime Density Analysis (LDA) and the OPTIMUS analysis framework",
    ),
    "hansen1992": Reference(
        key="hansen1992",
        citation=(
            "P. C. Hansen, "
            "'Analysis of discrete ill-posed problems by means of the L-curve', "
            "SIAM Review 1992, 34, 561-580."
        ),
        doi="10.1137/1034115",
        what="L-curve corner detection for automatic regularisation parameter selection in LDA",
    ),
    "hobson1998": Reference(
        key="hobson1998",
        citation=(
            "M. P. Hobson, A. N. Lasenby, "
            "'The entropic prior for distributions with positive and negative values', "
            "Mon. Not. R. Astron. Soc. 1998, 298, 905-908."
        ),
        doi="10.1046/j.1365-8711.1998.01707.x",
        what="sign-unrestricted entropy used for maximum-entropy LDA",
    ),
    "lorenzfonfria2006": Reference(
        key="lorenzfonfria2006",
        citation=(
            "V. A. Lorenz-Fonfria, H. Kandori, "
            "'Transformation of Time-Resolved Spectra to Lifetime-Resolved Spectra by "
            "Maximum Entropy Inversion of the Laplace Transform', "
            "Appl. Spectrosc. 2006, 60, 407-417."
        ),
        doi="10.1366/000370206776593654",
        what="multi-channel maximum-entropy inversion of the Laplace transform (M-MaxEnt-iLT)",
    ),
    "lorenzfonfria2007": Reference(
        key="lorenzfonfria2007",
        citation=(
            "V. A. Lorenz-Fonfria, H. Kandori, "
            "'Practical Aspects of the Maximum Entropy Inversion of the Laplace Transform "
            "for the Quantitative Analysis of Multi-Exponential Data', "
            "Appl. Spectrosc. 2007, 61, 74-84."
        ),
        doi="10.1366/000370207779701460",
        what="entropy choice, regularisation-parameter selection and error estimates in maximum-entropy LDA",
    ),
    "bryan1990": Reference(
        key="bryan1990",
        citation=(
            "R. K. Bryan, "
            "'Maximum entropy analysis of oversampled data problems', "
            "Eur. Biophys. J. 1990, 18, 165-174."
        ),
        doi="10.1007/BF02427376",
        what="singular-space algorithm and Bayesian posterior for the regularisation parameter in maximum-entropy LDA",
    ),
    "langowski1991": Reference(
        key="langowski1991",
        citation=(
            "J. Langowski, R. Bryan, "
            "'Maximum Entropy Analysis of Photon Correlation Spectroscopy Data Using a "
            "Bayesian Estimate for the Regularization Parameter', "
            "Macromolecules 1991, 24, 6346-6348."
        ),
        doi="10.1021/ma00023a045",
        what="Bayesian estimate of the regularisation parameter and covariance of the maximum-entropy solution",
    ),
    "steinbach2002": Reference(
        key="steinbach2002",
        citation=(
            "P. J. Steinbach, R. Ionescu, C. R. Matthews, "
            "'Analysis of Kinetics Using a Hybrid Maximum-Entropy/Nonlinear-Least-Squares "
            "Method: Application to Protein Folding', "
            "Biophys. J. 2002, 82, 2244-2255."
        ),
        doi="10.1016/S0006-3495(02)75570-7",
        what="hybrid maximum-entropy / nonlinear-least-squares kinetic inversion",
    ),
    "dorlhiac2017": Reference(
        key="dorlhiac2017",
        citation=(
            "G. F. Dorlhiac, C. Fare, J. J. van Thor, "
            "'PyLDM - An open source package for lifetime density analysis of "
            "time-resolved spectroscopic data', "
            "PLOS Comput. Biol. 2017, 13, e1005528."
        ),
        doi="10.1371/journal.pcbi.1005528",
        what="regularised lifetime density analysis in time-resolved spectroscopy",
    ),
    "lorenzfonfria2007b": Reference(
        key="lorenzfonfria2007b",
        citation=(
            "V. A. Lorenz-Fonfria, H. Kandori, "
            "'Bayesian Maximum Entropy (Two-Dimensional) Lifetime Distribution "
            "Reconstruction from Time-Resolved Spectroscopic Data', "
            "Appl. Spectrosc. 2007, 61, 428-443."
        ),
        doi="10.1366/000370207780466172",
        what="peak-to-peak prior model scaling and two-dimensional MaxEnt LDA reconstruction",
    ),
    "skilling1984": Reference(
        key="skilling1984",
        citation=(
            "J. Skilling, R. K. Bryan, "
            "'Maximum entropy image reconstruction: general algorithm', "
            "Mon. Not. R. Astron. Soc. 1984, 211, 111-124."
        ),
        doi="10.1093/mnras/211.1.111",
        what="Skilling-Bryan subspace MaxEnt optimisation and chi2 = N discrepancy criterion",
    ),
    "kumar2001": Reference(
        key="kumar2001",
        citation=(
            "A. T. N. Kumar, L. Zhu, J. F. Christian, A. A. Demidov, P. M. Champion, "
            "'On the Rate Distribution Analysis of Kinetic Data Using the Maximum Entropy Method: "
            "Applications to Myoglobin Relaxation on the Nanosecond and Femtosecond Timescales', "
            "J. Phys. Chem. B 2001, 105, 7847-7856."
        ),
        doi="10.1021/jp0101209",
        what="signed multi-exponential rate distribution inversion in pump-probe spectroscopy",
    ),
    "buchli2013": Reference(
        key="buchli2013",
        citation=(
            "B. Buchli, S. A. Waldauer, R. Walser, M. L. Donten, R. Pfister, N. Blochliger, "
            "S. Steiner, A. Caflisch, O. Zerbe, P. Hamm, "
            "'Kinetic response of a photoperturbed allosteric protein', "
            "Proc. Natl. Acad. Sci. U.S.A. 2013, 110, 11725-11730."
        ),
        doi="10.1073/pnas.1306323110",
        what="timescale-spectrum dynamical content metric in ultrafast IR spectroscopy",
    ),
    "stock2018": Reference(
        key="stock2018",
        citation=(
            "G. Stock, P. Hamm, "
            "'A non-equilibrium approach to allosteric communication', "
            "Phil. Trans. R. Soc. B 2018, 373, 20170187."
        ),
        doi="10.1098/rstb.2017.0187",
        what="RMS dynamical content profile D_RMS(tau) across probe frequencies",
    ),
    "gavish2014": Reference(
        key="gavish2014",
        citation=(
            "M. Gavish, D. L. Donoho, "
            "'The Optimal Hard Threshold for Singular Values is 4/sqrt(3)', "
            "IEEE Trans. Inform. Theory 2014, 60, 5040-5053."
        ),
        doi="10.1109/TIT.2014.2323359",
        what="Marchenko-Pastur singular-value noise floor estimator for automated spectral weighting",
    ),
}

# Cited on start-up, in this order: the software paper first, then the paper
# describing the analysis framework it implements.
_STARTUP_KEYS = ("pyrate_ta", "chameleon2022")

# Keys already logged in this session, so a repeated fit does not repeat the
# reference. Cleared by :func:`reset_citations`, which the tests use.
_LOGGED: set[str] = set()


def get_reference(key: str) -> Reference:
    """Look up one reference, listing the alternatives on failure."""
    try:
        return REFERENCES[key]
    except KeyError:
        raise KeyError(
            f"unknown reference {key!r}; available: {', '.join(sorted(REFERENCES))}"
        ) from None


def cite(*keys: str, once: bool = True) -> list[Reference]:
    """Log the reference(s) for a method that has just run.

    Parameters
    ----------
    *keys
        Reference keys, e.g. ``"vanstokkum2004"``.
    once
        Skip keys already logged in this session (the default). Pass ``False``
        to log unconditionally.

    Returns
    -------
    list of Reference
        The references actually logged, so a caller can attach them to a fit
        result.
    """
    emitted: list[Reference] = []
    for key in keys:
        ref = get_reference(key)
        if once and key in _LOGGED:
            continue
        _LOGGED.add(key)
        # Debug, not info: the start-up banner already lists what to cite, and
        # repeating a reference in the middle of every fit buries the result it
        # is meant to accompany. The record is kept -- the keys are still
        # collected, and -v shows them -- it is simply not shouted per run.
        logger.debug("Method reference (%s): %s", ref.what, ref)
        emitted.append(ref)
    return emitted


def reset_citations() -> None:
    """Forget which references have been logged (used by the tests)."""
    _LOGGED.clear()


def citation_text(keys: tuple[str, ...] | list[str] | None = None) -> str:
    """The "please cite" block, as a plain multi-line string.

    ``keys`` defaults to every reference: the software paper, then the paper
    describing the framework, then the two method references.
    """
    from .__about__ import __version__

    order = (
        list(keys)
        if keys is not None
        else list(_STARTUP_KEYS) + [k for k in REFERENCES if k not in _STARTUP_KEYS]
    )
    lines = [
        f"PyRATE-TA v{__version__} - if you publish results obtained with this software,",
        "please cite:",
    ]
    lines += [f"  [{i + 1}] {get_reference(k)}" for i, k in enumerate(order)]
    return "\n".join(lines)


def citation_notice(keys: tuple[str, ...] | list[str] | None = None) -> str:
    """Log the citation block through the ``pyrate`` logger and return it.

    Called by the console entry points at start-up. It goes to ``logger.info``
    rather than ``print`` so that a host application which has configured
    logging keeps control of where it appears.
    """
    text = citation_text(keys)
    logger.info("%s", text)
    return text


def print_citations(keys: tuple[str, ...] | list[str] | None = None) -> None:
    """Print the citation block to the console.

    One of the few sanctioned uses of ``print``: this is an explicit
    ``print_*`` helper for interactive use (``python -m pyrate.cite``).
    """
    print(citation_text(keys))


if __name__ == "__main__":  # pragma: no cover - console helper
    print_citations()
