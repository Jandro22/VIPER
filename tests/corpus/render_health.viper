# The frame must not be black and the HDR scene buffer must hold no NaN or Inf, behind the menu and in a fight.
load wvr seed 11 menu
step 60
assert render
load gauntlet seed 5 player countdown
step 400
assert render
assert all
