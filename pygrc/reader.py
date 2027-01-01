"""
Copyright (c) 2023 Aman Desai. All rights reserved.
"""
import os
import re
import pandas as pd
import numpy as np
import pathlib
import typing as tp

COLUMNS = ("Rad", "Vobs", "errV", "Vgas", "Vdisk", "Vbul", "SBdisk", "SBbul")
UNITS = ("kpc", "km/s", "km/s", "km/s", "km/s", "km/s", "L/pc^2", "L/pc^2")


class Reader:
    """Reader Class"""

    @staticmethod
    def read(
        filepath: os.PathLike,
        columns: tp.Sequence[str] = COLUMNS,
        units: tp.Sequence[str] = UNITS,
    ):
        """
        Reading a file

        Args:

        filepath : path of the file, .dat (SPARC rotmod) or .csv

        columns  : list of columns of a .dat file.

        units    : units of the columns.

        For .dat files, data.attrs holds "units" and, if the header gives it,
        "distance_mpc".
        """
        path = pathlib.Path(filepath)
        if path.suffix.lower() == ".dat":
            data = pd.DataFrame(np.loadtxt(path, ndmin=2), columns=list(columns))
            data.attrs["units"] = dict(zip(columns, units))
            with open(path) as file:
                distance = re.search(r"Distance\s*=\s*([\d.]+)\s*Mpc", file.readline())
            if distance:
                data.attrs["distance_mpc"] = float(distance.group(1))
            return data
        if path.suffix.lower() == ".csv":
            return pd.read_csv(path)
        raise ValueError("Format not supported")

    @staticmethod
    def drop_columns(data: pd.DataFrame, columns: list):
        """
        Drop columns from the DataFrame

        Args:

        data  :  pandas dataFrame

        columns: list of columns to be droped
        """
        if len(columns) != 0:
            data = data.drop(columns=columns)
        return data

    @staticmethod
    def read_corr(data: pd.DataFrame, row: int, column: int):
        """
        read a correlation matrix

        Args:

        data  :  pandas dataFrame.

        row   :  number of row element.

        column   :  number of column element.

        """
        return data.iloc[row, column]

    @staticmethod
    def correlation(data: pd.DataFrame):
        """
        provides correlation matrix for the DataFrame

        Args:

        data  :  pandas dataFrame
        """
        data = data.dropna(axis=1, how="all")
        m_corr = data.corr(method="pearson", numeric_only=True)
        return m_corr

    @staticmethod
    def len(data: pd.DataFrame):
        """
        number of rows in the dataframe

        Args:

        data  :  pandas dataFrame
        """
        return len(data)
