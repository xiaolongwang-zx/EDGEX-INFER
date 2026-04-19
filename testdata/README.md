# testdata

Small smoke-test inputs live here and are organized by task.

Use this layout:

```text
testdata/<task>/<model-or-case>/
```

Examples:

```text
testdata/detection/bus.jpg
testdata/classification/test_input.jpg
testdata/segmentation/test_input.jpg
testdata/instance_segmentation/bus.jpg
testdata/ocr/ppocrv3_crnn_en/gsoc.jpg
```

Keep this directory small enough for repository checkouts. Large validation
datasets should stay outside the repository and be referenced from
`manifests/models/*.yaml` or validation configuration.
