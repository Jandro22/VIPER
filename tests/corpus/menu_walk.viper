# Walk the menus by widget id. Every screen reached must have no overlapping, off-screen or overflowing widgets.
load wvr seed 7 menu
assert all
click main_menu.settings
assert all
click settings.bloom
click settings.tactical_radio
click settings.back
click main_menu.sortie
step 30
assert all
click briefing.2v2_furball
step 10
click briefing.launch
assert all
click preflight.launch_sortie
step 5 until countdown
assert all
key ESCAPE
step 2 until pause
assert all
click pause.controls
assert all
click controls.close
click pause.resume
step 200
assert all
