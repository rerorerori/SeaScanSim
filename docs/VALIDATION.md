# What has been tested

## Checks with a known answer

They need no recordings and run with `pytest`.

| File | Compares the simulator with |
|---|---|
| `test_closed_form.py` | formulas for flat ground, slopes, shadow length, speckle statistics, absorption |
| `test_element_reference.py` | an independent sum over the elements of a moving antenna |
| `test_engine.py`, `test_near_field_and_motion.py`, `test_scale_and_soft_labels.py`, `test_noise_objects_rays.py` | hand calculations for single parts |
| `test_fast.py` | the reference engine, setting by setting. Both share code, so an error in a shared part stays unseen |
| `test_motion.py` | separate integrals for a turning antenna |
| `test_xtf.py` | the library pyxtf |
| `quick/test_quick_review.py` | a plain sum over small squares for a pitched sonar over sloping ground (within 0.02 dB), energy of every part of a range cell, pulse length |
| `quick/test_quick_near.py` | a sum over the elements of an antenna with exact distances |
| `quick/` | a selection of the above in about a minute, and relations such as mirrored and turned scenes |

The tests were also tried on broken copies of the code, with 28 faults that were chosen by others after the tests had been frozen. The quick
tests found 8 and the full suite 16 (without `test_fast.py` and `test_legacy_frozen.py`). `quick/test_quick_details.py` was written afterwards,
knowing the faults; with it 26 are found, which is no longer a blind result. The other two did not change the output of the one scene we tried.
Passing the tests is a check, not proof.

A later outside review (January 2027) found errors that all tests had passed: among others a missing factor for a pitched sonar and a pulse
that was too long. They are listed in the changelog, and `test_quick_review.py` covers them. Two more readings of the
code followed in the same month. They found further errors that the tests had passed, most of them in options that are off by default
(`test_quick_audit.py`, `test_quick_reader.py`). The last
reader also named eight faults that the tests would miss. Put into the code, five of them were found by the quick tests and three were not:
the sign of the pitch in the vertical beam, the late echo at a batch border, and a falling chirp. All eight are covered now. More may be left.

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
