# Synthetic examples

`examples/demo.py` builds synthetic boxes, embeddings, and labels in memory to
exercise the public APIs without downloading datasets or model weights. It is a
**mock/synthetic example** and does not represent real CLIP or YOLO output.

The JSON schema used by `scripts/evaluate/evaluate_compliance.py --ground-truth`
is a list aligned with candidate-cache `image_paths`, where each item is a list
of relation pairs:

```json
[
  [
    {"person_box": [10, 20, 110, 220], "gear_box": [40, 25, 80, 85], "relation": "wear_helmet"}
  ]
]
```

A minimal standalone example is stored in `sample_ground_truth.json`.
