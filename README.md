<div align="center">

# PulseSense
### Robust Wrist-PPG Heart-Rate Estimation Under Everyday Motion

**A signal-processing and machine-learning study using the PPG-DaLiA dataset**

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Signal%20Processing-DSP-6A5ACD" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-F7931E?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Deep%20Learning-1D--CNN-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Dataset-PPG--DaLiA-008080" />
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-blue" />
</p>

**Can a wrist-worn optical sensor estimate heart rate reliably when the wearer is moving?**

This project investigates that question by comparing classical digital signal processing (DSP), engineered-feature machine learning, and a compact one-dimensional convolutional neural network (1D-CNN).

</div>

---

## Overview

Photoplethysmography (PPG) is widely used in smartwatches and fitness bands to estimate heart rate. It is convenient and non-invasive, but everyday movement—walking, cycling, climbing stairs, or even ordinary hand motion—can introduce artifacts that overlap with the pulse signal.

**PulseSense** studies how these artifacts affect heart-rate (HR) estimation and whether machine-learning models can improve estimates from wrist PPG and accelerometer signals.

The experiments use **PPG-DaLiA**, a public dataset containing wrist blood-volume-pulse (BVP/PPG), accelerometer recordings, and ECG-derived reference heart rate.

> **Research scope:** This repository evaluates heart-rate estimation and heart-rate-range classification. It does not diagnose arrhythmias, measure blood oxygen saturation (SpO₂), or constitute a clinically validated medical device.

## Research questions

1. How accurately can wrist PPG estimate ECG-derived heart rate during daily activities?
2. How does motion affect spectral and time-domain DSP estimators?
3. Can machine learning using PPG, HRV-related, signal-quality, and motion features reduce estimation error?
4. How well can the signal be grouped into bradycardic-range, normal-range, and tachycardic-range HR categories?
5. Does a compact 1D-CNN provide a useful comparison against engineered-feature models?

## Key results

The reported experiment processed **64,697 eight-second windows from 15 subjects**. The best overall HR estimator among the evaluated engineered-feature models was Random Forest.

| Method | MAE (bpm) | RMSE (bpm) | Pearson *r* |
|---|---:|---:|---:|
| DSP — spectral peak | 16.21 | 27.88 | 0.44 |
| DSP — peak detection / IBI | 9.30 | 15.57 | 0.75 |
| DSP — motion-aware tracking | 20.83 | 33.86 | 0.33 |
| ML — HistGradientBoosting | 8.39 | 13.50 | 0.81 |
| **ML — Random Forest** | **8.31** | **13.58** | **0.80** |

### HR-range classification

| Approach | Accuracy | Macro-F1 |
|---|---:|---:|
| Threshold on DSP tracking HR | 63.66% | 53.11% |
| Threshold on ML-regressed HR | 83.39% | 78.65% |
| Direct HistGradientBoosting classifier | 82.73% | **79.00%** |

The three HR ranges used in this experiment are:

- **Bradycardic-range:** below 60 bpm
- **Normal range:** 60–100 bpm
- **Tachycardic-range:** above 100 bpm

These are rate-range labels only—not clinical diagnoses. In particular, PPG-based rate classification cannot diagnose sinus tachycardia or an arrhythmia; clinical rhythm diagnosis requires ECG assessment.

### What the results suggest

- Machine learning reduced overall HR estimation error compared with the spectral-peak baseline.
- The largest gains appeared during higher-motion activities such as stairs, cycling, walking, and table soccer.
- At sitting/rest, the plain spectral estimator performed better than Random Forest in this experiment (2.65 bpm vs. 4.38 bpm MAE).
- The simple motion-aware tracking heuristic performed worse than the plain spectral estimator overall. This negative result is retained rather than hidden.
- The 1D-CNN achieved 8.36 bpm MAE in the subject-wise five-fold comparison; the corresponding HistGradientBoosting baseline achieved 8.64 bpm MAE. These results come from a separate evaluation protocol and should not be directly ranked against the LOSO table above.

**Important:** These are results from this particular dataset, pipeline, and validation setup. They should not be interpreted as proof of clinical accuracy or generalisation to other populations and devices.

## Visual results

### 1. Signal filtering and peak detection

The example compares a low-motion sitting window with a cycling window. It illustrates how movement can distort the waveform and complicate pulse-peak detection.

![PPG preprocessing and peak detection](assets/fig1_preprocessing_peaks.png)

### 2. Heart-rate estimation and agreement

The figure shows an example subject's HR tracking, estimated-versus-reference HR, and Bland–Altman agreement analysis.

![Heart-rate estimation results](assets/fig2_hr_results.png)

### 3. Performance across activities

The activity-wise comparison highlights the different error patterns at rest and during movement.

![Activity-wise error and HR distribution](assets/fig3_activity_distribution.png)

### 4. HR-range classification

The confusion matrix shows the direct classifier's predictions across the three HR-range categories.

![HR-range classification confusion matrix](assets/fig4_confusion_matrix.png)

---

## Methodology

```mermaid
flowchart TD
    A["PPG-DaLiA dataset"] --> B["Load wrist BVP/PPG, accelerometer and ECG-derived HR"]
    B --> C["Band-pass filtering and 8-second windowing"]
    C --> D["Signal processing"]
    D --> E["Spectral HR estimation"]
    D --> F["Peak detection and IBI"]
    F --> G["HRV-related features"]
    B --> H["Accelerometer motion features"]
    E --> I["Feature table"]
    G --> I
    H --> I
    I --> J["DSP baselines"]
    I --> K["Random Forest / Gradient Boosting"]
    C --> L["1D-CNN baseline"]
    J --> M["Evaluation and comparison"]
    K --> M
    L --> M
    M --> N["HR error, classification metrics and visualisations"]
```

### Processing pipeline

1. **Data loading:** Read wrist BVP/PPG, accelerometer, activity labels, and ECG-derived HR reference data.
2. **Filtering:** Apply a fourth-order Butterworth band-pass filter (0.5–8 Hz) using forward-backward filtering.
3. **Windowing:** Process 8-second windows with a 2-second shift. PPG is sampled at 64 Hz.
4. **Spectral estimation:** Apply a Hann window and FFT-based power-spectrum analysis; search the configured heart-rate frequency band.
5. **Peak and IBI analysis:** Detect systolic peaks, calculate inter-beat intervals (IBIs), and estimate HR.
6. **Feature extraction:** Calculate HRV-related, spectral, signal-quality, and accelerometer-derived motion features.
7. **Model training:** Evaluate Random Forest and Histogram Gradient Boosting models, alongside a small 1D-CNN baseline.
8. **Evaluation:** Report MAE, RMSE, correlation, within-5-bpm percentage, classification accuracy, macro-F1, and visual diagnostics.

### Feature groups

| Group | Examples |
|---|---|
| Spectral | Spectral HR, tracked HR, second-peak frequency, peak-power ratio, spectral SNR |
| Time-domain | Peak-based HR, mean IBI, number of valid IBIs |
| HRV-related | SDNN, RMSSD, pNN50 |
| Signal quality | Skewness, kurtosis, PPG standard deviation |
| Motion | Accelerometer standard deviation, dominant frequency, spectral concentration, overlap flag |

When derived from PPG, these variability measures are more precisely described as **pulse-rate variability (PRV)** features. They are not interchangeable with ECG-derived HRV measurements.

## Dataset

**PPG-DaLiA — PPG for Heart Rate Estimation**

- 15 subjects
- Empatica E4 wrist device
- Wrist BVP/PPG sampled at 64 Hz
- Three-axis accelerometer sampled at 32 Hz
- Chest ECG used to derive reference heart rate
- Eight daily-life activity categories
- 8-second HR windows shifted by 2 seconds

Dataset source: [UCI Machine Learning Repository — PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia)

Please obtain the dataset from its official source and follow its licence and usage conditions. The dataset is not bundled in this repository.

## Repository structure

```text
.
├── PPG_DaLiA_pipeline.ipynb       # End-to-end Google Colab notebook
├── assets/
│   ├── fig1_preprocessing_peaks.png
│   ├── fig2_hr_results.png
│   ├── fig3_activity_distribution.png
│   └── fig4_confusion_matrix.png
├── README.md
└── ppg_outputs/                   # Generated outputs (optional)
    ├── results.json
    ├── summary.txt
    ├── table_hr_estimation.csv
    ├── table_classification.csv
    ├── table_mae_by_activity.csv
    └── ...
```

The notebook generates the output tables, figures, and summary after execution. The `ppg_outputs/` folder above is an example of the generated-output layout; include it in your repository only if you want to publish those result files.

## Run the project

The main workflow is designed for **Google Colab**.

1. Download or open `PPG_DaLiA_pipeline.ipynb`.
2. Open [Google Colab](https://colab.research.google.com/).
3. Upload the notebook to Colab.
4. Select **Runtime → Change runtime type**. A GPU (such as T4) is recommended for the CNN section; the classical DSP and ML pipeline can run without a GPU.
5. Run the notebook from top to bottom.
6. Allow the dataset download and processing cells to complete.
7. Download the generated `ppg_outputs.zip` when prompted.

The notebook may need several gigabytes of temporary storage for the dataset. Runtime and download time depend on the Colab session and network.

### Local environment

The notebook imports common scientific Python and machine-learning packages, including:

- NumPy
- pandas
- SciPy
- Matplotlib
- scikit-learn
- PyTorch (for the CNN baseline)

For reproducibility, use the package versions recorded in your own environment and consider adding a pinned `requirements.txt` after validating the notebook in a clean runtime.

## Reproducibility and evaluation notes

- The classical DSP and engineered-feature HR models use **leave-one-subject-out (LOSO)** evaluation: each test fold holds out one subject.
- The CNN is evaluated with subject-wise five-fold cross-validation; the notebook also re-runs the gradient-boosting comparison on those folds.
- The LOSO and five-fold results are separate protocols. Compare models only when they share the same evaluation split.
- The notebook uses overlapping windows. Subject-wise splitting is important to reduce subject leakage.
- Results can vary with library versions, hardware, random seeds, and changes to preprocessing or model settings.

## Limitations

This is a preliminary research prototype, with several important limitations:

- The dataset contains only 15 subjects and one wrist-sensor platform.
- The participants are healthy; performance may not transfer to clinical populations.
- The study does not establish performance across all skin tones, age groups, or wearable devices.
- Motion artifacts remain difficult, particularly when movement cadence overlaps with pulse-related frequencies.
- Some HR estimates can be substantially wrong even when average error appears reasonable. The reported Random Forest Bland–Altman limits of agreement are approximately −26.6 to +26.6 bpm.
- The simple motion-aware tracker did not improve the overall result.
- PPG-derived HR and PRV features do not replace ECG-based rhythm analysis or clinical assessment.

## Future research directions

Potential next steps include:

- Developing a signal-quality-aware hybrid estimator that can select or reject unreliable estimates.
- Improving motion-artifact handling and testing it under controlled activity conditions.
- Evaluating on additional subjects, sensor types, and more diverse datasets.
- Reporting confidence intervals and repeated-seed results.
- Measuring model size, latency, and resource requirements for wearable deployment.
- Investigating optical-sensing reliability and measurement bias as a separate, carefully validated research direction.

**Related research idea:** Skin-pigmentation effects on finger/wrist PPG and pulse-oximetry reliability are a potential future project direction. That problem is not evaluated by the PPG-DaLiA heart-rate experiments in this repository and requires suitable SpO₂ reference data and dedicated validation.

## Technologies

`Python` · `NumPy` · `pandas` · `SciPy` · `Matplotlib` · `scikit-learn` · `PyTorch` · `Google Colab` · `Digital Signal Processing` · `Machine Learning`

## Author

**Thiyagarajan B**  
Department of Computer Science and Engineering  
Amrita Vishwa Vidyapeetham, Chennai, India

---

## Disclaimer

This repository is intended for academic and research purposes only. It is not a medical device, diagnostic system, or substitute for professional medical advice. Do not use its outputs to make clinical decisions.

## Citation

If you use or discuss this work, cite the repository and the PPG-DaLiA dataset. Add a formal paper citation here once the research manuscript has been accepted or published.

---

<div align="center">

**PulseSense — studying the limits of wearable heart-rate sensing in real-world motion.**

</div>
