# Two near-zero Forest IoU failures

Each comparison uses the same saved KP test pixels and a forest threshold of 0.5. IoU and recall are district-macro unless identified as pooled counts.

| Model and setup | Pooled KP-trained IoU on the same tiles | Shifted IoU | Shifted recall | Valid pixels called forest | Forest tiles with zero correct forest pixels |
|---|---:|---:|---:|---:|---:|
| U-Net+MFF+SE, KP excluding Group A | 20.19% | 2.91% | 2.92% | 0.64% | 12/15 |
| U-Net+SE, Nepal → KP | 33.29% | 0.83% | 0.88% | 0.52% | 31/65 |

## Group A · U-Net+MFF+SE

[Paired maps for Karak, Kohat, and Hangu](group-a.png)

The held-out model labeled **4,242 of 663,229** valid pixels as forest. Of the **115,238** actual reference forest pixels, it found **4,089** and missed **111,149**. The small predicted mask had 96.39% pooled forest precision. It was highly selective even though it recovered very little. All correct forest detections came from Karak, where district IoU fell from 44.06% to 8.72%. It produced no correct forest detections in Kohat or Hangu.

The Kohat and Hangu panels show reference forest strips with almost uniformly low forest scores. Even with Group A in training, Hangu IoU was 4.85% and Kohat was 11.65%. Removing the group removed 16 source training tiles from these three districts and replaced them with tiles from elsewhere in KP. The replacement pool actually had more forest by pixel share, **26.14% versus 22.47%**, so a scarcity of positive pixels by count does not explain the collapse. The result is consistent with poor transfer to Group A's dry, open woodland and scrub landscapes. Species, canopy density, and exact footprint alignment remain unavailable as causal checks for these archived tiles.

On an exploratory target-label threshold sweep, **0.05** gave **22.83% IoU** for the held-out model. It retained some useful score ordering below 0.5. This is retrospective headroom on this test cohort.

## Nepal → KP · U-Net+SE

[Paired maps for Kohistan, Swat, and Mansehra](nepal-to-kp.png)

The Nepal-trained model labeled **16,062 of 3,073,337** valid KP pixels as forest. It found **6,242 of 830,030** reference forest pixels and missed **823,788**. There were 65 tiles with reference forest. On 24 of them the model predicted zero forest pixels, and on 31 it correctly detected zero forest pixels.

The score maps contain structure, but it seldom clears 0.5. On reference forest, the median probability was **0.0145** and the 90th percentile was **0.181**. District-macro AUROC also dropped from **79.41%** with KP training to **66.70%** with Nepal training. A threshold mismatch contributes and the ranking became weaker as well. A target-label sweep reached **27.38% IoU at 0.01**, still below the pooled KP-trained model's **33.29% at 0.5**. This is a diagnostic bound over the sampled thresholds. Any deployable threshold would need source-only selection.

The Nepal-trained checkpoint reached **87.96%** IoU on local Nepal test data. Its failure appeared on the KP target. The transfer changes year, image processing, ecology, and how forest was labeled. The audited predictions establish which errors drove the score and cannot isolate which of those shifts caused them.

## What random guessing does here

On the same valid test pixels, a seeded independent 50/50 forest mask scored **11.99%** district-macro IoU on Group A and **19.25%** on all KP tiles. An all-non-forest mask scores **0%** Forest IoU on both targets. The random mask guesses forest on about half the pixels, so it hits more forest by chance while generating many more false positives. The comparison is specific to that guessing rate.

The figures show high-loss examples from distinct districts. Full-cohort counts, fixed-district comparisons, and probability quantiles are in [the diagnostic results](results.json).
