# K1 stereo depth

Offline Python tools for Booster K1 stereo depth on the Qualcomm QCS8550
Hexagon HTP v73. The X5 delivers rectified stereo pairs at 544 × 448.
The runtime packs luma into model inputs, runs LiteAnyStereo V2, then
converts disparity to metres with `Z = fx * baseline_m / disparity`.
Use `RectifiedStereoCalib.scaled_for` when the model runs at another resolution.
Disparities at or below 0.5 pixels give zero depth. Depth saturates at 20 m.

`read_clip_header` reads a 72-byte K1CLIP01 header. `parse_x5_calib_payload`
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
3. Export the adapted model as fixed-shape ONNX opset 17. Compare its
   disparity with PyTorch before conversion. Use `QuantizationSpec` for
   W8A8, W8A16 or FP16. For mixed precision, pass the result of
   `build_16bit_overrides_from_node_names` as QNN quantization overrides.
4. Pass `HtpTargetConfig().to_htp_backend_dict(graph_name)` as the HTP
   backend configuration when generating the QNN context. The cross-compiled
   C++17 on-device runner lives in `runtime/k1_stereo_qnn/` (see its README for
   `aarch64` build flags, `--pipeline`, and `--tee-listen` TCP fan-out). The
   model weights and Qualcomm QNN SDK remain external to this package.

## Evaluate a saved dump

From this directory in the activated workspace environment, run

```sh
python tools/eval_depth.py --dump-dir /data/dump --label las2-s \
  --reference-dir /data/ref --reference-prefix fast_foundationstereo \
  --vio-cache /data/vio_obs_cache.json --json-out /tmp/k1-scores.json
```

Supply either comparison source or both. The CLI reads little-endian float32
metres from `depth_fNNNN.f32` and `<reference-prefix>_fNNNN.f32`. The dump's
`header.json` supplies width and height. Without a header the CLI assumes
the reference dimensions. Predictions resize bilinearly to the reference grid.

Dense scores average frames with valid pairs. Coverage counts all pixels.
The existing VIO cache maps decimal frame IDs to three arrays of columns,
rows and camera depths in metres. Each observation contributes one valid
3 × 3 patch median. The report pools observations across frames and gives
the median VIO-to-prediction scale. Unscored metrics are null.
