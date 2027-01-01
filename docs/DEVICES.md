# Instruments and how far each is supported

| Profile | Documented | Configurable | Implemented | Calibrated | Validated |
|---|---|---|---|---|---|
| `klein_3000h_445` | yes | yes | yes | in part, one survey | no independent instrument-level test |
| `legacy_v4` | yes, beam differs from the data sheet | yes | yes | in part, one survey | as above |
| `edgetech_2205_120` | in part: pulse, sampling and number format; beams unknown | yes | yes | no | no |
| `imagenex_sportscan_800` | yes | yes | geometry only | no | no |

A profile with an unknown receiver raises an error instead of using another sonar's levels. `borrow_receiver_from` allows
geometry studies; levels made that way must not be compared with recordings.
The physics engine uses the vertical beam and tilt of the profile; its Gaussian shape and side-lobe level are assumed.
