import numpy as np
import pandas as pd


def group_sums(values, keys):
    """
    Somme de `values` par groupe défini par `keys`.

    Chaque groupe est sommé comme le ferait Series.sum() sur ses éléments pris
    dans leur ordre d'origine. Le résultat est donc identique au bit près à
    celui de ``df.groupby(keys).apply(lambda d: ....sum())``, mais sans
    construire un sous-DataFrame par groupe. On n'utilise pas
    ``groupby().sum()`` : plus rapide encore, il fait une sommation compensée
    (Kahan) dont les arrondis diffèrent légèrement.

    Parameters
    ----------
    values: Series ou dataframe
        valeurs à sommer (chaque colonne séparément pour un dataframe)
    keys: Series ou liste de Series
        variables de regroupement, alignées sur `values`

    Returns
    -------
    sums: Series ou dataframe
        somme par groupe, indexée par les clés triées (groupes vides absents)
    """
    if isinstance(keys, pd.Series):
        keys = [keys]
    grouped = values.groupby(keys, sort=True)
    labels = sorted(grouped.indices)
    positions = [grouped.indices[k] for k in labels]
    names = [k.name for k in keys]
    if len(keys) == 1:
        index = pd.Index(labels, name=names[0])
    else:
        index = pd.MultiIndex.from_tuples(labels, names=names)
    if isinstance(values, pd.DataFrame):
        return pd.DataFrame({c: _sum_positions(values[c], positions)
                             for c in values.columns}, index=index)
    return pd.Series(_sum_positions(values, positions), index=index)


def _sum_positions(values, positions):
    """
    Somme de `values` (Series) sur chaque groupe de positions.
    """
    array = values.to_numpy()
    if array.dtype.kind == 'f':
        # Series.sum() remplace les valeurs manquantes par 0 avant la somme,
        # comme np.nansum
        return [np.nansum(array[pos]) for pos in positions]
    return [values.iloc[pos].sum() for pos in positions]


def weighted_sum(df, by, col, weight='wgt'):
    """
    Total pondéré de `col` par groupe : équivalent exact, et beaucoup plus
    rapide, de ``df.groupby(by).apply(lambda d: (d[col]*d[weight]).sum())``.

    Parameters
    ----------
    df: dataframe
        bassin d'individus
    by: str ou liste de str
        variables de regroupement
    col: str
        variable à totaliser
    weight: str
        variable de pondération (défaut='wgt')
    """
    if isinstance(by, str):
        by = [by]
    return group_sums(df[col] * df[weight], [df[k] for k in by])


def weighted_sums(df, by, cols, weight='wgt'):
    """
    Totaux pondérés de plusieurs variables par groupe (une colonne par
    variable), en ne calculant les groupes qu'une fois. Chaque colonne est
    identique à ``weighted_sum(df, by, col, weight)``.
    """
    if isinstance(by, str):
        by = [by]
    products = pd.DataFrame({c: df[c] * df[weight] for c in cols})
    return group_sums(products, [df[k] for k in by])


def sum_rows(block):
    """
    Somme des lignes d'un tableau 2D, additionnées une à une de la première à
    la dernière, les valeurs manquantes comptant pour 0.

    C'est l'ordre d'addition qu'appliquait DataFrame.sum() aux tableaux de
    type objet du code d'origine; np.sum(axis=0) peut regrouper les termes
    autrement et donner des arrondis différents.
    """
    block = np.where(np.isnan(block), 0.0, block)
    total = block[0].copy()
    for row in block[1:]:
        total += row
    return total


def set_row(table, row, columns, values):
    """
    Équivaut à ``table.loc[row, columns] = values``, mais affecte les valeurs
    une à une avec .at : pandas traite sinon chaque colonne par un chemin
    générique beaucoup plus lent. Comme .loc, .at crée la colonne si elle
    n'existe pas encore.
    """
    for column, value in zip(columns, values):
        table.at[row, column] = value
    return
