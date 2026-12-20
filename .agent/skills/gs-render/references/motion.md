# Motion controls

A pose file contains fixed controls, for example `{"rotation":{"forearm_R":[0,20,0]},"expression":{"blink_L":1}}`. Use the v1 rig's bone names and rotation conventions (XYZ degrees) and its expression keys (0 to 1). Omit unsupported channels.

A motion file gives duration in seconds and strictly increasing key times. For instance a camera-only move on a PLY uses

```json
{"duration":2,"keys":[
  {"time":0,"camera":{"yaw":0,"zoom":1,"pan":[0,0]}},
  {"time":2,"camera":{"yaw":45,"zoom":1.3,"pan":[0,0.1]}}
]}
```

Each key can also carry rotation and expression objects like the pose. Each named channel interpolates independently with smoothstep and holds its first and last values beyond its keyed interval. Key the initial value explicitly. Unkeyed channels retain --pose or CLI settings. Sample times start at zero and end before duration. Repeat a value to hold a pose.

--yaw rotates in degrees. --pan X Z shifts the view center horizontally and vertically in model units after yaw. --zoom multiplies the initial fit. Use --background "#223344" for an opaque background.

For secondary motion supply --physics from the same build and optionally --scene with its solver timeline. These flags apply to motion only. The solver advances in frame order on the posed points. Compare the same clip without physics if accessories drift.
