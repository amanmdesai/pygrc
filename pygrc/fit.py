"""
Copyright (c) 2023 Aman Desai. All rights reserved.
"""
from itertools import combinations
from iminuit import Minuit
from iminuit.cost import LeastSquares, NormalConstraint
import numpy as np
import typing as tp
import matplotlib.pyplot as plt


class Fit:
    """
    Class to make fitting easier
    relies on iminuit for fitting
    """

    def __init__(
        self,
        data_x: tp.Sequence,
        data_y: tp.Sequence,
        *args: tp.Union[float, tp.Sequence[float]]
    ):
        """
        Args:
            data_x (tuple): input data on x axis
            data_y (tuple): input data on y axis
            *args (float): Takes initial parameter values


        """
        self.args = args
        self.data_x = np.asarray(data_x, dtype=float)
        self.data_y = np.asarray(data_y, dtype=float)
        self.err = None

    def fit_lsq(
        self,
        function: tp.Callable,
        limit: tp.Union[float, tp.Sequence[float]],
        err: tp.Union[float, tp.Sequence[float]],
        bools: tp.Optional[tp.Sequence[bool]] = None,
        priors: tp.Optional[tp.Dict[str, tp.Tuple[float, float]]] = None,
        minos: bool = True,
    ):
        """
        function to fit a given curve with least_square
        Args:
            function: the definition of function
            limit (float): limits for the parameters
            err (float): uncertainty on data_y
            bools: to say if any parameters are fixed
            priors: Gaussian constraints, {parameter name: (mean, sigma)}
            minos: run MINOS errors if the fit is valid
        Returns:
            iminuit object. Check m.valid before using the result.
            m.fval / m.ndof is the reduced chi-square.

        Example:

        ```python
        pygrc.Fit(x, y, 1,1).fit_lsq(function,[(-1,10),(-2,10)],.1)
        ```
        here we have two variables and two parameters (initial values of parameters is 1.)
        where [..] are the limits for the two parameter and .1 is the error.


        """
        self.err = np.broadcast_to(np.asarray(err, dtype=float), self.data_y.shape)
        cost = LeastSquares(self.data_x, self.data_y, self.err, function)
        for name, (mean, sigma) in (priors or {}).items():
            cost = cost + NormalConstraint(name, mean, sigma)
        m = Minuit(cost, *self.args)
        m.limits = limit
        if bools is not None:
            m.fixed = bools
        m.simplex()
        m.migrad(iterate=10)
        m.hesse()
        if minos and m.valid:
            m.minos()
        return m

    def get_profile(self, m: Minuit, par: str):
        """
        function to get profile curve for a given parameter
        Args:
            m: iminuit object
            par (str): name of the parameter
        """
        if par not in m.parameters:
            raise ValueError("Please Enter a valid variable")
        x, y, _ = m.mnprofile(par)
        fig, ax = plt.subplots()
        ax.plot(x, y - m.fval)
        ax.axhline(1, linestyle=":", color="grey")
        ax.set_xlabel(par)
        ax.set_ylabel(r"$\Delta\chi^2$")
        ax.set_title("Profile likelihood for parameter " + par)
        fig.savefig(par + "_profile.pdf")
        return fig

    def draw_contours(self, m: Minuit, var: tp.Union[str, tp.Sequence[str]]):
        """
        function to get 68% and 95% contours for pairs of parameters
        Args:
            m: iminuit object
            var (list): name of the parameters. At least 2 required.
        """
        if isinstance(var, str) or len(var) <= 1:
            raise ValueError("Takes two or more parameters as input")
        for _var in var:
            if _var not in m.parameters:
                raise ValueError(f"Please Enter a valid variable, not {_var}")
        figures = []
        for _var1, _var2 in combinations(var, 2):
            fig = plt.figure()
            m.draw_mncontour(_var1, _var2, cl=[0.68, 0.95])
            fig.savefig(_var1 + "_" + _var2 + "_profile.pdf")
            figures.append(fig)
        return figures

    def fit(self, m: Minuit, function: tp.Callable, confidence: bool = True):
        """
        function to plot the data with the fitted curve
        Args:
            m: iminuit object
            function: the definition of function
            confidence (bool) : if confidence is needed set true else false
        """
        fit_x = np.linspace(self.data_x.min(), self.data_x.max(), 200)
        fig, ax = plt.subplots()
        ax.errorbar(
            self.data_x,
            self.data_y,
            yerr=self.err,
            marker="o",
            linestyle="none",
            label="Data",
        )
        ax.plot(fit_x, function(fit_x, *m.values), color="C1", label="Fit")
        if confidence and m.covariance is not None:
            # boostrapping method was inspired from https://iminuit.readthedocs.io/en/stable/notebooks/error_bands.html
            samples = np.random.default_rng(0).multivariate_normal(
                m.values, m.covariance, size=1000
            )
            lower, upper = np.array([tuple(lim) for lim in m.limits]).T
            curves = [function(fit_x, *p) for p in np.clip(samples, lower, upper)]
            for percent, alpha in ((95, 0.25), (68, 0.5)):
                band = np.percentile(
                    curves, [50 - percent / 2, 50 + percent / 2], axis=0
                )
                ax.fill_between(
                    fit_x,
                    *band,
                    facecolor="C1",
                    alpha=alpha,
                    label=f"{percent}% Confidence Region",
                )

        ax.legend()
        fig.savefig("fit_curve.pdf")
        return fig
