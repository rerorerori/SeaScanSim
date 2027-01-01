# What has been tested

## Checks with a known answer

They need no recordings and run with `pytest`.

| File | Compares the simulator with |
|---|---|
| `test_closed_form.py` | formulas for flat ground, slopes, shadow length, speckle statistics, absorption |
| `test_element_reference.py` | an independent sum over the elements of a moving antenna |
| `test_engine.py`, `test_near_field_and_motion.py`, `test_scale_and_soft_labels.py`, `test_noise_objects_rays.py` | hand calculations for single parts |
| `test_fast.py` | the reference engine, setting by setting |
| `test_motion.py` | separate integrals for a turning antenna |
| `test_xtf.py` | the library pyxtf |
| `quick/` | a selection of the above in about a minute, and relations such as mirrored and turned scenes |

The quick tests were also tried on broken copies of the code. Of 28 faults that were chosen by others after the tests had been frozen, they
found 8. Passing them is a first check, not proof; run the full suite before a release.

## Comparison with recordings

`presets.calibrated` holds effective values fitted to one processed survey of one towed 445 kHz sonar. The same survey was looked at many
times while the model was built, so agreement with it proves little. Known differences:

- real sand has more very dark cells, mostly close to class borders;
- real rock has more detail below about 1 m;
- rock is easier to recognise in `randomized` data than in the recordings;
- fading between pings is imitated by an assumed yaw; the recordings do not single out the cause.

No independent test against recordings has been passed, and no other sonar has been compared successfully.

## Not shown

That the output matches a given instrument, that it predicts absolute echo levels, or that training with it improves a network on real data.
