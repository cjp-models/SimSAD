"""prive.cap() plafonne chaque type d'heures du CES par son propre facteur.

Avant la correction (point S2 du dossier NJ, décembre 2026), le facteur AVD
était appliqué une seconde fois aux heures AVQ et les heures AVD n'étaient
jamais plafonnées.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import pytest

from simsad.policy import policy
from simsad.prive import prive


def test_cap_applique_chaque_facteur_a_ses_heures():
    p = prive(policy())
    p.compute_supply()
    offre = p.registry.loc[1, ['supply_avq', 'supply_avd']]
    # Région 1 : demande AVQ = 2 x l'offre, demande AVD = 4 x l'offre.
    p.count.loc[(1, 1), 'hrs_avq'] = 2.0 * offre['supply_avq']
    p.count.loc[(1, 1), 'hrs_avd'] = 4.0 * offre['supply_avd']
    users = pd.DataFrame({'region_id': [1, 2],
                          'ces_hrs_avq': [10.0, 10.0],
                          'ces_hrs_avd': [10.0, 10.0]})
    out = p.cap(users)
    assert out.loc[0, 'ces_hrs_avq'] == pytest.approx(5.0)
    assert out.loc[0, 'ces_hrs_avd'] == pytest.approx(2.5)
    # Région 2 : aucune demande comptée, donc aucun plafonnement.
    assert out.loc[1, ['ces_hrs_avq', 'ces_hrs_avd']].tolist() == [10.0, 10.0]
