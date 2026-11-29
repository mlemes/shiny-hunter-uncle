"""walk: no reset. buttons.csv is a short walk loop in grass or a cave, repeated until a wild
battle starts (methods/walk_attempt.py); SparkleNet and the sound detector score the battle
intro, and flee.csv leaves a battle that is not shiny. Built and tested; not yet run on the
Switch."""

from switchbot.methods.base import Method

METHOD = Method(
    "walk",
    "Walk in grass or a cave, flee each wild battle: SparkleNet and the sound decide",
    reset=False,
    walk=True,
    flee=True,
    record_s=6.0,  # ADJUST: seconds recorded per walking chunk
)
