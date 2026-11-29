"""soft_reset: reset, the target's buttons, record the battle intro of a static encounter;
the histogram scores the window before the cut (as for Arceus). Verified live on the Switch 2."""

from switchbot.detectors.histogram import histmodel as hm
from switchbot.methods.base import Method

METHOD = Method(
    "soft_reset",
    "Soft reset into a battle (static Pokemon): the histogram scores the intro",
    window=(hm.T, hm.OFFSET),
)
