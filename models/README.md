# Ego vehicle model

`ego_graphite_sedan.glb` is the **Graphite four-door sedan** by Innerscene, distributed under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). [Source](https://www.innerscene.com/tools/library/3d-parts/graphite-four-door-sedan-eed96d12).

The source lists dimensions of about 4.87 m long, 2.23 m wide, and 1.45 m high. `ego_car.py` rotates its longitudinal axis to +Y (vehicle forward) and places its base at Z = 0. The file is needed by the default ego-car view in `live_reality.py` and the AV2 replay; `--no-ego` disables it in the live mode.
