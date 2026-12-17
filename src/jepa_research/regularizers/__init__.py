"""Loss terms added on top of the base JEPA prediction loss.

base.py           the plug-in interface (LossTerm, Forward) every extra loss uses
anti_collapse.py  none / ema_target / vicreg / sigreg
aux.py            none / idm (inverse dynamics, Strohm et al.)
sur.py            SUR: slot-usefulness floor + growth ceiling (sur.enabled)
"""

from .anti_collapse import EMATarget, build_anti_collapse
from .aux import build_aux
from .base import Forward, LossTerm
from .sur import SURTerm, build_sur

__all__ = ["Forward", "LossTerm", "EMATarget", "build_anti_collapse", "build_aux", "SURTerm", "build_sur"]
