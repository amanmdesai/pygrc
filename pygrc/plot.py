"""
Copyright (c) 2023 Aman Desai. All rights reserved.
"""
import matplotlib.pyplot as plt
import pandas as pd
from pygrc.reader import Reader, COLUMNS, UNITS
import numpy as np
from iminuit import Minuit
import typing as tp


class Plot:
    """Class for Generating Matplotlib Plots"""

    def __init__(self):
        """ """
        self.units_dict: dict = dict(zip(COLUMNS, UNITS))

    def _label(self, column: str) -> str:
        unit = self.units_dict.get(column)
        return f"{column} ({unit})" if unit else column

    @staticmethod
    def _errors(data: pd.DataFrame, column: str):
        return data["errV"] if column == "Vobs" and "errV" in data else None

    def _scatter(self, data: pd.DataFrame, column_x: str, column_y: str):
        if not data[column_x].any() or not data[column_y].any():
            return None
        fig, ax = plt.subplots()
        ax.errorbar(
            data[column_x],
            data[column_y],
            yerr=self._errors(data, column_y),
            linestyle="none",
            marker="o",
        )
        ax.set_xlabel(self._label(column_x))
        ax.set_ylabel(self._label(column_y))
        ax.set_title(f"{column_y} vs {column_x}")
        fig.savefig(column_x + "_" + column_y + ".pdf")
        plt.show()
        return fig

    def plot(self, data: pd.DataFrame, column_x: str, column_y: str):
        """
        function to plot data on x axis and y axis.
        Args:
            data  :  pd.DataFrame
            column_x: name of dataframe's column for x axis
            column_y: name of dataframe's column for y axis

        """
        return self._scatter(data, column_x, column_y)

    def overlap(
        self,
        data: pd.DataFrame,
        column_x: str,
        column_y: list,
        x_label: str = "",
        y_label: str = "",
        save_name: str = "",
    ):
        """
        function to plot several y data on the same x axis.
        Args:
            data  :  pd.DataFrame
            column_x (str): name of dataframe's column for x axis
            column_y (list): names of dataframe's columns for y axis
            x_label (str): label for the x axis
            y_label (str): label for the y axis
            save_name (str): title, also used in the file name
        """
        if not isinstance(column_x, str):
            raise ValueError("Please Enter a single column as string for X axis")
        if not isinstance(column_y, list):
            raise ValueError("Please Enter a List for Y axis")
        fig, ax = plt.subplots()
        for column in column_y:
            ax.errorbar(
                data[column_x],
                data[column],
                yerr=self._errors(data, column),
                linestyle="none",
                marker="o",
                label=column,
            )
        ax.set_xlabel(x_label or self._label(column_x))
        ax.set_ylabel(y_label)
        ax.set_title(save_name)
        ax.legend()
        fig.savefig(column_x + "_" + "vars" + "_" + save_name + ".pdf")
        return fig

    def plot_all(
        self,
        data: pd.DataFrame,
    ):
        """
        function to plot all the possible plots from data.
        Args:
            data  :  pd.DataFrame
        """
        for column_x in data.columns:
            for column_y in data.columns:
                if column_x != column_y:
                    self._scatter(data, column_x, column_y)

    def corr_map(self, data: pd.DataFrame):
        """
        function to plot correlation map.
        Args:
            data  :  pd.DataFrame
        """
        m_corr = Reader.correlation(data)
        fig, ax = plt.subplots()
        image = ax.imshow(m_corr, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(m_corr)), m_corr.columns, rotation=90)
        ax.set_yticks(range(len(m_corr)), m_corr.columns)
        fig.colorbar(image, ax=ax)
        fig.savefig("correlation.pdf")
        plt.show()
        return fig

    def rotation(self, data: pd.DataFrame):
        """
        function for plotting galaxy rotation curve
        Args:
            data  :  pd.DataFrame

        """
        return self.plot(data, "Rad", "Vobs")

    def plot_grc(
        self,
        data: pd.DataFrame,
        m: Minuit,
        function: tp.Callable,
        name: str,
        title: str,
        ax,
    ):
        """
        function to overlay a fitted model on the observed rotation curve.
        Args:
            data  (pd.DataFrame) : data
            m : Minuit  Object
            function: the definition of function without parameters values
            name: label of the model
            title: string name of the galaxy
            ax: matplotlib axes, can be shared between models
        """
        x = np.linspace(data["Rad"].min(), data["Rad"].max(), 200)

        if "Data" not in ax.get_legend_handles_labels()[1]:
            ax.errorbar(
                data["Rad"],
                data["Vobs"],
                yerr=self._errors(data, "Vobs"),
                marker="o",
                color="black",
                linestyle="none",
                label="Data",
            )
        ax.plot(x, function(x, *m.values), linestyle="--", label=name)
        ax.legend()
        ax.set_xlabel("Radius (kpc)")
        ax.set_ylabel("Velocity (km/s)")
        ax.set_title(title)
        ax.figure.savefig(title + "rot_fit.pdf")
        return ax
