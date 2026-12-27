# AlphaEarth transfer from Nepal 2022 to KP 2020

The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.

**Forest IoU 31.34%** across 15 equally weighted districts and 60 fixed test tiles.

Forest precision 84.81%, recall 36.01%, false-positive rate 4.40%. JRC forest share 25.32%.

The frozen Nepal-trained linear SVM used its original decision threshold. Each target tile was selected from district geometry before looking at JRC labels. JRC forest covers at least half of the 30 m pixel. AlphaEarth 10 m embeddings were averaged and normalized on the same grid.

This test measures agreement with JRC 2020 on a separate cohort. It combines a change in country, year, and reference map. The original 2015 KP cohort is unavailable to AlphaEarth. JRC was used only for evaluation.

Reference: [European Commission JRC Global Forest Cover 2020 v4](https://doi.org/10.2905/JRC.3KATEH8).

| District | Forest IoU | JRC forest pixels |
|---|---:|---:|
| abbottabad | 52.68% | 45,508 |
| battagram | 40.74% | 66,998 |
| buner | 35.20% | 70,269 |
| hangu | 7.42% | 874 |
| haripur | 50.41% | 68,623 |
| karak | 27.00% | 7,718 |
| kohat | 16.22% | 7,792 |
| kohistan | 2.49% | 43,657 |
| lower_dir | 19.15% | 53,015 |
| malakand | 11.24% | 33,053 |
| mansehra | 48.03% | 73,719 |
| nowshera | 41.03% | 34,400 |
| shangla | 43.37% | 48,240 |
| swat | 19.47% | 54,256 |
| tor_ghar | 55.65% | 88,669 |
