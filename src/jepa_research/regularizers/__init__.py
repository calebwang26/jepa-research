"""Loss terms added on top of the base JEPA prediction loss.

base.py           the plug-in interface (LossTerm, Forward) every extra loss uses
anti_collapse.py  none / ema_target / vicreg / sigreg
aux.py            none / idm (inverse dynamics, Strohm et al.) / bc (action from one note)
streams.py        I13 blocks with their own job: slow, prog (streams.<block>.enabled); I17's body block range
body.py           I17: body block loss (streams.body.enabled), contact-gate BCE (predictor.contact_gate.enabled)
ring.py           I15 compass ring block: unit-circle pairs + circular uniformity (streams.ring.enabled)
sur.py            SUR: slot-usefulness floor + growth ceiling (sur.enabled)
evo.py            evo: per-slot fitness judged by the IDM head + reset of unfit slots (evo.enabled)
"""

from .anti_collapse import EMATarget, build_anti_collapse
from .aux import build_aux
from .base import Forward, LossTerm, StepContext
from .evo import EvoTerm, build_evo
from .sur import SURTerm, build_sur

__all__ = [
    "Forward", "LossTerm", "StepContext", "EMATarget", "build_anti_collapse", "build_aux",
    "SURTerm", "build_sur", "EvoTerm", "build_evo",
]
