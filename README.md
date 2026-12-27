# PinkSight

A student prototype that gives a second opinion on suspicious spots in mammograms: more like benign, or more like malignant?

**PinkSight is not a medical device. The final decision always rests with a radiologist.**

## What is in this folder

| File | What it does |
|---|---|
| `notebook/PinkSight_Training_v2.ipynb` | Teaches and tests the AI. Runs in Google Colab. |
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
| `pinksight_model_v2.zip` | The trained AI. **You add this in Part 1.** If an older `pinksight_model.zip` is also here, the app uses the newer version. |
| `pinksight_scanner.zip` | The trained scanner, from the version 3 notebook. Without it, the app only checks spots you mark yourself. |

## Part 1. Train the AI

1. Open https://colab.research.google.com on a laptop and sign in with a Google account.
2. **File → Upload notebook**, then choose `PinkSight_Training_v2.ipynb`.
3. **Runtime → Change runtime type → T4 GPU → Save**.
4. **Runtime → Run all**. Keep the tab open until `pinksight_model_v2.zip` downloads.
5. Put `pinksight_model_v2.zip` in this folder, next to `app.py`. Do not unzip it.

## Part 2. Put the app online

1. On https://github.com, create a new public repository called `pinksight`.
2. Choose **uploading an existing file** and drag in everything from this folder, including `pinksight_model_v2.zip`. Press **Commit changes**.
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
- Without the scanner file, it only judges a spot that a person has already noticed.
- It learned from film scans collected in the United States. It has not been tested on modern digital scans or on Kenyan patients.

## Data

Lee, R. S., Gimenez, F., Hoogi, A., Miyake, K. K., Gorovoy, M., & Rubin, D. L. (2017). A curated mammography data set for use in computer-aided detection and diagnosis research. *Scientific Data, 4*, 170177. https://doi.org/10.1038/sdata.2017.177

Lekamlage, C. D., Afzal, F., Westerberg, E., & Cheddad, A. (2020). *Mini-DDSM: Mammography-based automatic age estimation*. https://arxiv.org/abs/2010.00494

Suckling, J., et al. (1994). The Mammographic Image Analysis Society digital mammogram database. (Mini-MIAS)
