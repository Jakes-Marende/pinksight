# PinkSight

A student prototype that gives a second opinion on suspicious spots in mammograms: more like benign, or more like malignant?

**PinkSight is not a medical device. The final decision always rests with a radiologist.**

## What is in this folder

| File | What it does |
|---|---|
| `notebook/PinkSight_Training_v2_1_team.ipynb` | Teaches and tests version 2.1, the AI the app uses. Needs a computer with a strong NVIDIA card. |
| `notebook/PinkSight_Training_v2.ipynb` | Teaches and tests version 2. Runs in Google Colab. |
| `notebook/PinkSight_Training_v3_scanner.ipynb` | Teaches and tests the scanner. Run it after version 2 is on GitHub. |
| `notebook/PinkSight_Training.ipynb` | The first version, kept as a record. |
| `app.py` | The web app people see. |
| `image_tools.py` | Checks and cleans up each picture. |
| `model_tools.py` | Loads the trained AI, refuses pictures that are not mammograms, and gets the answer. |
| `scan_tools.py` | Looks for suspicious spots across a whole mammogram. |
| `report.py` | Makes the PDF summaries. |
| `static/` | The app's look: colours and layout (`look.css`), font, icon and drawing. |
| `START_PINKSIGHT.bat` | Starts the app on a Windows computer with a double-click. |
| `requirements.txt` | The list of free tools the app needs. |
| `tests/` | Automatic checks that everything still works. |
| `pinksight_model_v2_1.zip` | The settings, test results and test pictures of version 2.1. The app always uses the newest version it finds. |
| `pinksight_part_1_of_10.zip` to `pinksight_part_10_of_10.zip` | The ten AIs that make up version 2.1. **All ten must be here.** |
| `pinksight_model_v2.zip` and `pinksight_model.zip` | Versions 2 and 1, kept so that you can go back. |
| `windows_engine/` | The same AIs in the form that Windows needs. |
| `pinksight_scanner.zip` | The trained scanner, version 3 (run 2). It adds the experimental whole-breast scan. Remove this file and the app only checks spots you mark yourself. |

## Part 1. The trained AI

Version 2.1 is already trained and in this folder, so you can go straight to Part 2.

It was tested on 509 pictures from 235 patients it had never seen:

| Measure | Version 1 | Version 2 | Version 2.1 |
|---|---|---|---|
| Malignant spots caught (recall) | 90.2% | 88.8% | **92.1%** |
| Benign spots cleared (specificity) | 35.7% | 51.0% | 41.8% |
| Overall skill (AUC, where 0.5 is guessing) | 0.775 | 0.819 | 0.836 |

All three versions were tested on the same patients, so these patients have been used three times. Each version's line between benign and malignant was set on other patients.

To train it again, run `notebook/PinkSight_Training_v2_1_team.ipynb` from top to bottom. It took 2.5 hours on an NVIDIA RTX 3080 Ti laptop card.

## Part 2. Put the app online

1. On https://github.com, create a new public repository called `pinksight`.
2. Choose **uploading an existing file** and drag in everything from this folder, including the folders. GitHub accepts at most 100 files at a time, and at most 25 MB per file. Press **Commit changes**.
3. On https://share.streamlit.io, sign in with GitHub. Click **Create app**, then **Yup, I have an app**. Choose the `pinksight` repository, branch `main`, main file `app.py`.
4. You get a link that works on any phone or laptop.

## Part 3. Run it on a Windows computer without internet

1. Copy this whole folder to a computer that has internet and double-click `START_PINKSIGHT.bat`. The first start fetches everything it needs into the folder `windows_tools`. It takes a few minutes and installs nothing on the computer itself.
2. The app opens in the browser. Keep the black window open while you use it.
3. From then on it works offline. To use it on a hospital computer without internet, copy the whole folder, including `windows_tools`, to that computer with a USB stick and double-click the same file.

On a Mac or Linux computer, install Python 3.12 or newer, open a terminal in this folder and run:

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Running the automatic checks

```
python -m pip install pytest
python -m pytest
```

## Limits to be honest about

- It misses some lesions and marks some healthy tissue. "No suspicious spot found" does not mean the breast is healthy.
- The main check only judges a spot that a person has already noticed. On ordinary healthy tissue it usually says "likely malignant".
- The whole-breast scan is experimental. On 222 digital mammograms with a cancer from China, it marked nothing on 21% of them. It left 66% of 203 healthy ones clear.
- It learned from film scans collected in the United States. It has not been tested on Kenyan patients.

## Data

Lee, R. S., Gimenez, F., Hoogi, A., Miyake, K. K., Gorovoy, M., & Rubin, D. L. (2017). A curated mammography data set for use in computer-aided detection and diagnosis research. *Scientific Data, 4*, 170177. https://doi.org/10.1038/sdata.2017.177

Lekamlage, C. D., Afzal, F., Westerberg, E., & Cheddad, A. (2020). *Mini-DDSM: Mammography-based automatic age estimation*. https://arxiv.org/abs/2010.00494

Suckling, J., et al. (1994). The Mammographic Image Analysis Society digital mammogram database. (Mini-MIAS)

Cui, C., et al. (2021). *The Chinese Mammography Database (CMMD)*. The Cancer Imaging Archive. https://doi.org/10.7937/tcia.eqde-4b16. Used only for testing the scan, with the lesion outlines from TOMPEI-CMMD (The Cancer Imaging Archive). Both are CC BY 4.0.
