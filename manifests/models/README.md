# model manifests

Model manifests describe how a model is used by EdgeX-Infer.

Each manifest should include:

- task type
- model file paths
- source URL or local source note
- SHA256 checksums
- input tensor shape and color/layout assumptions
- preprocessing parameters
- postprocessing parameters
- labels, charset, or other auxiliary files
- smoke-test input paths
- default artifact output directory

Use this layout:

```text
manifests/models/<task>/<model>.yaml
```

Current manifests:

```text
manifests/models/detection/yolov8n.yaml
manifests/models/detection/yolo11n.yaml
manifests/models/detection/yolo26n.yaml
manifests/models/classification/mobilenetv2.yaml
manifests/models/segmentation/deeplabv3.yaml
manifests/models/instance_segmentation/yolov8n_seg.yaml
manifests/models/instance_segmentation/yoloe_26n_seg.yaml
manifests/models/ocr/ppocrv3_crnn_en.yaml
```

The manifests are the stable entry point for future `edgex-convert`,
`edgex-bench`, and `edgex-validate` workflows. Keep large model files out of
git and store only paths plus checksums here.
