import numpy as np 
import pandas as pd 
import os 
from functools import partial
from itertools import product
import multiprocessing as mp 
from scipy.optimize import minimize 
data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),'simsad/data')

class prefs:
    """
    Préférences pour la prise en charge de la perte d'autonomie

    Cette classe permet de modéliser les préférences par rapport à la prise en charge de la perte d'autonomie.
    """
    def __init__(self):
        pars = pd.read_csv(os.path.join(data_dir,'params_prefs_smaf.csv'),delimiter=';',low_memory=False,header=None)
        pars_labels = ['rpa','ri','chsld','public','profit','tx_serv_inf','tx_serv_avq','tx_serv_avd','wait_time','cost']
        pars['vars'] = pars_labels
        pars.set_index('vars',inplace=True)
        pars.columns = np.arange(1,15)
        pars.loc['nonprofit',:] = 0.0
        pars.loc['home',:] = 0.0
        self.pars = pars
        return 
    def utility(self,row):
        """
        Fonction qui calcule l'utilité pour un individu. 

        Parameters
        ----------
        row: dataframe
            arguments (variables) de la fonction d'utilité

        Returns
        -------
        u: float
            utilité de l'individu
        """
        u = 0.0
        u += self.pars.loc[row['milieu'],row['smaf']]
        u += self.pars.loc[row['supplier'],row['smaf']]
        u += self.pars.loc['tx_serv_inf',row['smaf']]*row['tx_serv_inf']
        u += self.pars.loc['tx_serv_avq',row['smaf']]*row['tx_serv_avq']
        u += self.pars.loc['tx_serv_avd',row['smaf']]*row['tx_serv_avd']
        u += self.pars.loc['wait_time',row['smaf']]*row['wait_time']
        u += self.pars.loc['cost',row['smaf']]*row['cost']*1e-3
        return u
    def compute_utility(self,users):
        """
        Fonction qui calcule l'utilité pour l'ensemble d'un groupe en unité et en valeur monétaire. 

        Parameters
        ----------
        users: dataframe
            Bassin d'individus d'un milieu de vie donné

        Returns
        -------
        users: dataframe
            Bassin d'individus d'un milieu de vie donné
        """
        # Même calcul que utility(), sur toutes les lignes à la fois : chaque
        # coefficient est lu selon le profil de la ligne, et les 7 termes sont
        # additionnés dans le même ordre, ce qui donne les mêmes bits.
        pars = self.pars
        tab = pars.to_numpy()
        j = pars.columns.get_indexer(users['smaf'])
        i_milieu = pars.index.get_indexer(users['milieu'])
        i_supplier = pars.index.get_indexer(users['supplier'])
        if (j < 0).any() or (i_milieu < 0).any() or (i_supplier < 0).any():
            raise KeyError('profil, milieu ou fournisseur absent des préférences')

        def coef(var):
            return tab[pars.index.get_loc(var), j]

        u = 0.0
        u = u + tab[i_milieu, j]
        u = u + tab[i_supplier, j]
        u = u + coef('tx_serv_inf')*users['tx_serv_inf'].to_numpy()
        u = u + coef('tx_serv_avq')*users['tx_serv_avq'].to_numpy()
        u = u + coef('tx_serv_avd')*users['tx_serv_avd'].to_numpy()
        u = u + coef('wait_time')*users['wait_time'].to_numpy()
        u = u + coef('cost')*users['cost'].to_numpy()*1e-3
        users['utility'] = u

        k = pars.columns.get_indexer(users['iso_smaf'])
        if (k < 0).any():
            raise KeyError('profil absent des préférences')
        users['utility_in_dollars'] = 1000*u / -tab[pars.index.get_loc('cost'), k]
        return users





