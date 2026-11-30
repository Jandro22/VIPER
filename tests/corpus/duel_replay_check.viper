# A player duel with real flight inputs must replay bit for bit: rewind to a snapshot, and from tick 0 (replay-check).
load wvr seed 7 player countdown
step 200
hold W 25
mouse 40 -15 20
key SPACE
step 300
key 2
hold SHIFT 60
mouse -30 10 30
step 400
rewind 250
step 120
replay-check
assert all
