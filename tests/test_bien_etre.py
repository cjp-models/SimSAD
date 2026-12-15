"""prefs.compute_utility (vectorisée) donne les mêmes bits que prefs.utility.

Le calcul ligne par ligne (users.apply(prefs.utility, axis=1), puis une boucle
sur les 14 profils pour utility_in_dollars) a été remplacé en décembre 2026
par un calcul sur toutes les lignes à la fois. Ce test compare les deux au
bit près, NaN compris.
"""
import os
import sys
from itertools import product

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from simsad.prefs import prefs


def bits(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64)).view(np.int64)


def bassin():
    rng = np.random.default_rng(1234)
    combos = list(product(['home', 'rpa', 'ri', 'chsld'],
                          ['public', 'profit', 'nonprofit'], range(1, 15)))
    users = pd.DataFrame(combos * 5, columns=['milieu', 'supplier', 'smaf'])
    n = len(users)
    users['iso_smaf'] = users['smaf']
    for c in ['tx_serv_inf', 'tx_serv_avq', 'tx_serv_avd']:
        users[c] = rng.uniform(0.0, 100.0, n)
        users.loc[rng.random(n) < 0.05, c] = np.nan   # comme les régions 17 et 18
        users.loc[rng.random(n) < 0.05, c] = 100.0
    users['wait_time'] = rng.uniform(0.0, 24.0, n)
    users['cost'] = rng.uniform(0.0, 3000.0, n)
    return users


def reference(p, users):
    """Calcul ligne par ligne d'avant décembre 2026."""
    users = users.copy()
    users['utility'] = users.apply(p.utility, axis=1)
    users['utility_in_dollars'] = 0.0
    for s in range(1, 15):
        cond = (users['iso_smaf'] == s)
        users.loc[cond, 'utility_in_dollars'] = 1000*users.loc[cond, 'utility'] / -p.pars.loc['cost', s]
    return users


def test_memes_bits_que_le_calcul_ligne_par_ligne():
    p = prefs()
    users = bassin()
    ref = reference(p, users)
    out = p.compute_utility(users.copy())
    for c in ['utility', 'utility_in_dollars']:
        assert out[c].dtype == ref[c].dtype
        assert np.array_equal(bits(out[c]), bits(ref[c]))
    assert out.drop(columns=['utility', 'utility_in_dollars']).equals(users)


def test_bassin_vide():
    out = prefs().compute_utility(bassin().iloc[:0].copy())
    assert len(out) == 0 and {'utility', 'utility_in_dollars'} <= set(out.columns)


def test_milieu_inconnu():
    users = bassin()
    users.loc[0, 'milieu'] = 'inconnu'
    with pytest.raises(KeyError):
        prefs().compute_utility(users)
