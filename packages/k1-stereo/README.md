# K1 stereo depth

Offline Python tools for Booster K1 stereo depth on the Qualcomm QCS8550
Hexagon HTP v73. The X5 delivers rectified stereo pairs at 544 × 448.
The runtime packs luma into model inputs, runs LiteAnyStereo V2, then
converts disparity to metres with `Z = fx * baseline_m / disparity`.
Use `RectifiedStereoCalib.scaled_for` when the model runs at another resolution.
Disparities at or below 0.5 pixels give zero depth. Depth saturates at 20 m.

`read_rrd_calib` reads rectified stereo calibration from an `exoego:v2` `.rrd` recording. `parse_x5_calib_payload`
accepts the 490-byte calibration body or the 498-byte TCP record. The prefix
contains little-endian magic `0xCA11B42E` and the body size. The captured
format has no separate version field.

## Export and compile

1. Put the model in evaluation mode and call `replace_instance_norms` from
   `k1_stereo.htp_ops`. Separate spatial means and division by the square
   root avoid QNN normalization fusion.
2. Replace feature correlation with `CorrelationVolume4D(channels, max_disp=48)`
   for 192 input disparities at quarter resolution. Apply
   `ContextUpsample3x3Conv()` to the scaled disparity, resize the nine planes
   with nearest interpolation, and sum with the learned softmax weights.
3. Export the adapted model as fixed-shape ONNX opset 17 (with `Mul + ReduceSum`
   soft-argmin rather than `Conv1x1`, which drifts under int8 weight quantization).
   Compare its disparity with PyTorch before conversion. For maximum W8A8 metric
   accuracy without close-range saturation, use `build_head16_noclip_overrides`
   (12 lightweight post-aggregation head tensors pinned to `[0, 1]` softmax and
   `[0, 128 px]` disparity) together with `--use_per_channel_quantization`,
   `--param_quantizer_calibration sqnr`, `--algorithms cle`, and
   `--act_quantizer_calibration percentile --percentile_calibration_value 99.95`.
   Generate all three JSON configs in one step with:

   ```sh
   python tools/make_qnn_configs.py --out-dir /tmp/k1-qnn-cfg --graph-name las2s_head16 \
     --qnn-sdk-root "$QNN_SDK_ROOT"
   ```

4. Pass `HtpTargetConfig().to_htp_backend_dict(graph_name)` (or the generated
   `htp_backend.json` / `htp_ext.json`) when generating the QNN context binary.
   For ultra-fast (`104–237 fps` concurrent) or low-power (`power_saver` SVS)
   operation, `k1_stereo.zip_stereo` provides `ZipStereo` (0.15M) and `ZipStereoM`
   (1.46M) built on `QARepBlock` + 2D cost volume. The cross-compiled C++17
   on-device runner lives in `runtime/k1_stereo_qnn/` (supports `--pipeline`,
   `--tee-listen`, `--input-norm imagenet` 256×3 LUT, `--perf-profile`, `--target-fps`,
   `--output-mode logits_sigmoid`, and `--refine-context`); build and test it with
   the `k1-stereo-runtime-*` pixi tasks (see its README). The model weights and
   Qualcomm QNN SDK remain external to this package.

## Evaluate a depth recording

From this directory in the activated workspace environment, run

```sh
python tools/depth_to_rrd.py --stream depth.k1dep --out /data/las2-s.rrd
python tools/eval_depth.py --depth-rrd /data/las2-s.rrd --label las2-s \
  --reference-rrd /data/fast_foundationstereo.rrd \
  --vio-cache /data/vio_obs_cache.json --json-out /tmp/k1-scores.json
```

Supply either comparison source or both. The CLI reads `DepthImage` frames
(`/world/rig_00/cam_00/stereo/depth` by default, `--depth-entity` and
`--reference-entity` to change) and matches prediction and reference on the
`frame` timeline. The reference must be on the reference grid; predictions
resize bilinearly to it.

Dense scores average frames with valid pairs. Coverage counts all pixels.
The existing VIO cache maps decimal frame IDs to three arrays of columns,
rows and camera depths in metres. Each observation contributes one valid
3 × 3 patch median. The report pools observations across frames and gives
the median VIO-to-prediction scale. Unscored metrics are null.
