# End-to-end VMamba-Tiny on the full AI-ForestWatch archive split

Trained 30,194,897 encoder and head parameters using all 639 eligible KP training tiles across 15 districts. The original 86 validation tiles selected epoch 3 of 8. The seed, ImageNet initialization, learning rate, and batch size match the original 84-tile end-to-end run.

| Fixed test target | Tiles | 84-tile training | Full archive training | Change (pp) |
|---|---:|---:|---:|---:|
| KP | 70 | 36.89% | 37.52% | +0.63 |
| NP | 75 | 62.92% | 72.71% | +9.80 |

District-macro Forest IoU at threshold 0.5. All training tiles are from 2015 KP. The archive uses audited tile assignments and lacks verified georeferenced footprints.
