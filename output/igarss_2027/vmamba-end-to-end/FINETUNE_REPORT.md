# VMamba-Tiny end-to-end fine-tuning

One pooled KP fit on the original 84 training tiles and fixed source validation split. The complete encoder and segmentation head trained from the same six-band ImageNet initialization and head initialization as the frozen pilot. The end-to-end learning rate was 0.0001 and the frozen-head run used 0.001. The end-to-end encoder used training-mode stochastic depth.

Best validation epoch 7 of 12.

| Target | Tiles | Frozen head IoU | End-to-end IoU | Change (pp) |
|---|---:|---:|---:|---:|
| KP | 70 | 35.15% | 36.89% | +1.74 |
| NP | 75 | 63.24% | 62.92% | -0.32 |

Scores use district-macro Forest IoU and a 0.5 threshold. This comparison covers one seed, one KP source setup, and two fixed targets.
