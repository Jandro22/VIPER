# Spectate a 2v2 to its end, then drive the replay theater with the mouse alone.
load 2v2 seed 3 spectate countdown
step 40000 render none until debrief
assert all
click debrief.replay_theater
step 10
assert all
click replay.tab.3d_director
step 30
click replay.tab.3d_chase_blue
step 30
click replay.tab.3d_free_orbit
step 30
click replay.speed_4x
step 60
assert all
click replay.back
step 2 until debrief
assert all
