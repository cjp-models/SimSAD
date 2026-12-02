import pandas as pd
import numpy as np
import os
from functools import lru_cache
from itertools import product
data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),'simsad/data')
pd.options.mode.chained_assignment = None


@lru_cache(maxsize=None)
def read_needs():
    """
    Lecture de needs.csv, faite une seule fois par session : le fichier est
    relu à chaque création des bassins d'individus sinon.
    """
    reg = pd.read_csv(os.path.join(data_dir,'needs.csv'),
        delimiter=';',low_memory=False,dtype='float64')
    return (tuple(reg['inf'].to_list()), tuple(reg['avq'].to_list()),
            tuple(reg['avd'].to_list()))


class needs:
    """
    Besoins en heures de soutien à l'autonomie

    Cette classe permet de quantifier les besoins en heures de soutien (soins infirmiers, les AVQ et les AVD)
    par profil Iso-SMAF.
    """
    def __init__(self):
        inf, avq, avd = read_needs()
        self.inf = list(inf)
        self.avq = list(avq)
        self.avd = list(avd)
        return
    def annual_hours(self, care, smaf, days_per_year):
        """
        Fonction qui attribue à chaque individu ses besoins annuels en heures.

        Parameters
        ----------
        care: str
            type de soutien ('inf', 'avq' ou 'avd')
        smaf: series
            profil Iso-SMAF (1 à 14) de chaque individu
        days_per_year: int
            nombre de jours par année

        Returns
        -------
        hours: series
            besoins annuels en heures de chaque individu
        """
        per_day = getattr(self, care)
        hours = {s: per_day[s-1]*days_per_year for s in range(1, len(per_day)+1)}
        return smaf.map(hours).astype('float64')
