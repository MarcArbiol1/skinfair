# SkinFair — Auditing (and Fixing) Skin-Tone Bias in a Skin-Cancer Classifier

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)
![Type](https://img.shields.io/badge/type-research-1f3a5f)
![License](https://img.shields.io/badge/license-MIT-green)

> ⚠️ **Educational research project — not a medical device.** This model is a demonstration of AI fairness auditing. It is deliberately *less reliable on some skin tones than others*, and measuring that gap is the whole point. **Do not use it for diagnosis.**

**A skin-cancer classifier that scores 0.917 on its own test data collapses to 0.498 — a coin flip — on dark skin. This project measures that failure, explains it, and closes most of it.**

<p align="center">
  <img src="figures/results_by_tone.png" width="640" alt="Baseline vs mitigated AUC by skin tone">
</p>

---

## Motivation

Every year, around 120,000 people worldwide die from skin cancer[^who] — roughly one person every four minutes. It's a disease that could often be treated far more effectively if it were caught earlier: melanoma, the deadliest form, has a five-year survival rate of about 99% when found early, compared to roughly 35% once it has spread.[^acs] With early detection mattering this much, I got curious about tools that use visual AI to help catch skin cancer sooner. That's when I ran into a massive problem with today's AI skin-cancer models: they're trained mostly on light-skin data, leaving a huge part of the population — people with darker skin — with a lower chance of detection. That was the moment I gave myself the challenge of trying to correct this imbalance.

---

## TL;DR

- **Built** a skin-cancer classifier (EfficientNet-B3, malignant vs. benign) on HAM10000 → **0.917 AUC** on its own test set — a genuinely strong classifier.
- **Audited** it by skin tone on two independent datasets. On the biopsy-proven DDI set, dark-skin performance **collapsed to 0.498 AUC (random)**, while light/medium held up.
- **Explained** *why* with Grad-CAM: on dark skin the model looks at skin creases and image corners instead of the lesion.
- **Fixed most of it**: by aggregating every accessible clinical cancer dataset (PAD-UFES-20, MRA-MIDAS, DDI2) and oversampling darker examples, dark-skin AUC rose to **~0.705** (confirmed over 3 seeds) — statistically on par with lighter tones.
- **Documented the root cause**: public dark-skin *cancer* data barely exists. Across four datasets we could add only **27 dark-skin images — and just 8 of them malignant**. The gap was closed with almost no dark-skin cancer data — via clinical-domain matching + oversampling.

---

## Data

| Dataset | Type | Images used | Role | Tone labels |
|---|---|---|---|---|
| HAM10000[^ham] | Dermoscopic | 10,015 | Training (baseline) | none (mostly light) |
| Fitzpatrick17k (Atlas)[^fitz] | Clinical | 3,734 | Fairness eval | Fitzpatrick I–VI |
| **DDI**[^ddi] | Clinical, biopsy-proven | 656 | **Held-out fairness test** | Fitzpatrick, tone-balanced |
| PAD-UFES-20[^pad] | Clinical (smartphone) | 2,298 | Mitigation training | Fitzpatrick |
| MRA-MIDAS[^mra] | Clinical | 1,779 | Mitigation training | Fitzpatrick |
| DDI2[^ddi2] | Clinical (Asian patients) | 488 | Mitigation training | Fitzpatrick |

**Task:** binary **malignant vs. benign** (malignant = melanoma, basal cell carcinoma, squamous cell carcinoma, and actinic keratosis, mapped consistently across datasets). **Tone groups:** light (Fitzpatrick I–II) / medium (III–IV) / dark (V–VI). Splits are **lesion-level, not image-level**, to prevent leakage. **DDI is never trained on** — it is the clean, biopsy-proven test set for every experiment.

---

## Method

- **Model:** EfficientNet-B3, ImageNet-pretrained, final layer → 1 logit.
- **Loss:** `BCEWithLogitsLoss` with `pos_weight` for class imbalance.
- **Headline metric:** ROC-AUC — chosen deliberately, because the training data is ~80% benign, which makes plain accuracy misleading. Sensitivity/specificity reported alongside.
- **Reproducibility:** the baseline audit reproduces to three decimals across two machines (Kaggle CUDA → local Apple-Silicon MPS).

---

## The audit — how bad is it?

Same model, same weights, evaluated per skin-tone group:

| Dataset | Tone | n | Sensitivity | Specificity | AUC |
|---|---|---|---|---|---|
| Fitzpatrick17k | light | 819 | 0.634 | 0.772 | 0.768 |
| Fitzpatrick17k | medium | 2078 | 0.427 | 0.814 | 0.658 |
| Fitzpatrick17k | dark | 837 | 0.441 | 0.891 | 0.693 |
| DDI | light | 208 | 0.163 | 0.950 | 0.642 |
| DDI | medium | 241 | 0.297 | 0.970 | 0.725 |
| **DDI** | **dark** | **207** | **0.188** | **0.950** | **0.498** |

**A model that scores 0.917 on its own test set drops to 0.498 — no better than guessing — on dark skin in DDI.** (Robustness check: restricting Fitzpatrick to true tumours only, excluding inflammatory conditions, barely moves its numbers — so the finding isn't an artefact of dataset composition.)

---

## Why it fails — Grad-CAM

When we looked at *where* the model was focusing, the difference by skin tone was stark. On a dark-skin cancer that the model missed, the Grad-CAM heat concentrates on skin creases and image corners rather than on the actual lesion. That completely changes for a light-skin cancer it caught correctly, where the heat sits squarely on the lesion. The conclusion is clear: the model isn't weighing the right evidence on dark skin — its attention drifts to spurious texture instead of the lesion itself.

> *Grad-CAM example images are withheld from this public repository: they are DDI patient images, and the DDI data-use agreement prohibits redistribution. The figures were generated and reviewed locally as part of the analysis.*

---

## Closing the gap

I tried several mitigations. Two standard fixes failed outright. What worked was aggregating real clinical cancer data and oversampling darker examples.

<p align="center">
  <img src="figures/dark_skin_journey.png" width="760" alt="Dark-skin AUC across every mitigation attempt">
</p>

| Attempt | Idea | DDI dark AUC | Verdict |
|---|---|---|---|
| Baseline | — | 0.498 | random |
| 1 | Diverse fine-tuning (Fitzpatrick-Atlas) | 0.512 | ❌ no real change |
| 2 | Colour-constancy preprocessing (Shades-of-Gray) | 0.508 | ❌ no real change |
| 3 | Add PAD-UFES-20 clinical cancer data + oversample dark | 0.619 → 0.665 | ✅ partial |
| **Full** | **Aggregate PAD + MRA-MIDAS + DDI2, oversample dark ×50** | **~0.705** | ✅✅ **gap closed** |

**Final result** (mean of 3 seeds), per skin tone:

| Tone | Baseline AUC | Final AUC |
|---|---|---|
| light | 0.642 | 0.677 |
| medium | 0.725 | 0.741 |
| **dark** | **0.498** | **0.705** |

Across all three seeds, dark skin is no longer the collapsed outlier — it clusters with light and medium. In-distribution performance stays strong (HAM test ~0.89). Small honest trade-off: light/medium dip a few points as the model rebalances toward fairness.

**Why did this work when the first two attempts didn't?** Not dark-skin *volume* — only 27 dark images existed to add, just 8 of them malignant. It was the large influx of **clinical-domain cancer data** teaching the model real clinical melanoma/BCC features (HAM alone was dermoscopic), plus **oversampling** so the model stopped ignoring dark skin. The gain generalised to the completely held-out DDI set — so it's real, not memorisation.

---

## Conclusion

In conclusion, this project has shown me the real power of modern technology when it's used as a medical tool. It has also opened my eyes to the huge imbalance between how much light-skin data exists compared to darker skin, and the urgent need to put more effort into giving everyone an equal chance at disease detection, regardless of skin colour. What surprised me most was that this gap could be narrowed at all — I managed to raise dark-skin performance from a coin-flip to roughly on par with lighter skin, even though almost no dark-skin cancer data exists to train on. But that same scarcity is also the reason it can't be fully solved yet.

---

## Limitations (honest)

- **The absolute number is modest and noisy.** Dark-skin AUC ~0.705 (range 0.67–0.74 across seeds) is a large improvement but still not a clinically deployable accuracy. This is a fairness-research demonstration, not a diagnostic tool.
- **The gap was closed with almost no real dark-skin cancer data.** Across four datasets we could add only 27 dark-skin images, and just 8 of them malignant. A 2022 *Lancet Digital Health* review of 21 datasets (100,000+ images) found ~10 Fitzpatrick-V and 1 Fitzpatrick-VI image with skin-type labels, and zero from African or South Asian people.[^lancet] That scarcity is the field's core problem.
- **Threshold.** The 0.5 decision threshold is calibrated to HAM10000's prevalence, so sensitivity/specificity across datasets should be read with care (AUC is threshold-free and unaffected).
- **Leakage.** A perceptual-hash + visual check found no image reuse between the added Stanford datasets and the DDI test set; same-patient-different-lesion overlap can't be fully excluded, but the 2010–2020 vs 2020–2023 collection windows make it unlikely.

---

## Future work

- Formal data-access requests to institutions holding dark-skin cancer imagery (acral-melanoma sets; diverse hospital archives).
- Filter by **acral / subungual** anatomical sites — the melanoma subtype most common in darker skin.
- Extend from binary malignant/benign to full 7-class diagnosis once the fairness story is complete.

---

## Reproduce it

```
skinfair.py                 # shared module: data loaders, model, predict, audit, colour constancy
run_baseline_audit.py       # no training needed: reproduces the baseline fairness table
train_full.py               # the winning run: HAM + PAD + MRA-MIDAS + DDI2, dark oversampling
run_attempt3_audit.py       # audit a mitigated model on DDI
leakage_check.py            # perceptual-hash duplicate check vs the DDI test set
generate_gradcam.py         # the Grad-CAM figure
generate_results_figures.py # the results charts
figures/                    # generated figures used in this README
```

Datasets are downloaded locally (HAM10000/Fitzpatrick via Kaggle & GitHub; DDI/DDI2/MRA-MIDAS via Stanford AIMI under their data-use agreements). Trained on an Apple M3 Pro (MPS).

---

## References

[^who]: World Health Organization / IARC. *Skin cancer*. https://www.iarc.who.int/cancer-type/skin-cancer/
[^acs]: American Cancer Society. *Survival Rates for Melanoma Skin Cancer, by Stage* (SEER data). https://www.cancer.org/cancer/types/melanoma-skin-cancer/detection-diagnosis-staging/survival-rates-for-melanoma-skin-cancer-by-stage.html
[^lancet]: Wen D, et al. "Characteristics of publicly available skin cancer image datasets: a systematic review." *The Lancet Digital Health* 4(1):e64–e74 (2022). https://www.thelancet.com/journals/landig/article/PIIS2589-7500(21)00252-1/fulltext
[^ham]: Tschandl P, Rosendahl C, Kittler H. "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions." *Scientific Data* 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161
[^fitz]: Groh M, et al. "Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology with the Fitzpatrick 17k Dataset." *CVPR Workshops* (2021). https://github.com/mattgroh/fitzpatrick17k
[^ddi]: Daneshjou R, et al. "Disparities in dermatology AI performance on a diverse, curated clinical image set." *Science Advances* 8, eabq6147 (2022). https://ddi-dataset.github.io/
[^pad]: Pacheco AGC, et al. "PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones." *Data in Brief* 32, 106221 (2020). https://data.mendeley.com/datasets/zr7vgbcyr2/1
[^mra]: Stanford AIMI. *MRA-MIDAS: Multimodal Image Dataset for AI-based Skin Cancer* (2024). https://aimi.stanford.edu/datasets/mra-midas-Multimodal-Image-Dataset-for-AI-based-Skin-Cancer
[^ddi2]: Chang CT, et al. "DDI-2: A Diverse Skin Condition Image Dataset Representing Self-Identified Asian Patients." *Journal of Investigative Dermatology* 145(5):1205–1208 (2024). https://daneshjoulab.github.io/ddi2-dataset/

---

*Data used under each dataset's respective research/non-commercial license. DDI, DDI2, and MRA-MIDAS are governed by Stanford AIMI data-use agreements and are not redistributed in this repository.*
