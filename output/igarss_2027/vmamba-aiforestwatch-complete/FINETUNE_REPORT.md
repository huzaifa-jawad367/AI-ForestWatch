# End-to-end VMamba-Tiny · complete AI-ForestWatch archive

District-macro Forest IoU: **36.90%** on 117 original test tiles.

All 30,194,897 parameters trained using 929 source training tiles. The 116 validation tiles selected epoch 4 of 9. Training used six optical bands at native 256 × 256 size, the original audited split, masked BCE plus Dice, AdamW at 0.0001, and seed 42.

This benchmark uses the original 17-district archive. It differs from the IGARSS 15-district split in tile membership and evaluated pixels.

| Test district | Forest IoU |
|---|---:|
| abbottabad | 7.08% |
| battagram | 52.52% |
| buner | 43.28% |
| chitral | 56.69% |
| hangu | 7.00% |
| haripur | 32.79% |
| karak | 27.39% |
| kohat | 15.66% |
| kohistan | 60.07% |
| lower_dir | 21.55% |
| malakand | 22.87% |
| mansehra | 48.99% |
| nowshehra | 44.09% |
| shangla | 36.72% |
| swat | 58.30% |
| upper_dir | 55.36% |
