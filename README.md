# PinkSight

A student prototype that gives a second opinion on suspicious spots in mammograms: more like benign, or more like malignant?

By Kerama Sylvia and Harlet Ongaya, School of Informatics and Innovative Systems, JOOUST.

**PinkSight is not a medical device. The final decision always rests with a radiologist.**

## What is in this folder

| File | What it does |
|---|---|
| `notebook/PinkSight_Training.ipynb` | Teaches and tests the AI. Runs in Google Colab. |
| `app.py` | The web app people see. |
| `image_tools.py` | Checks and cleans up each picture. |
| `model_tools.py` | Loads the trained AI and gets its answer. |
| `report.py` | Makes the PDF summary. |
| `requirements.txt` | The list of free tools the app needs. |
| `tests/` | Automatic checks that everything still works. |
| `pinksight_model.zip` | The trained AI. **You add this in Part 1.** |

## Part 1. Train the AI

1. Open https://colab.research.google.com on a laptop and sign in with a Google account.
2. **File → Upload notebook**, then choose `PinkSight_Training.ipynb`.
3. **Runtime → Change runtime type → T4 GPU → Save**.
4. **Runtime → Run all**. Keep the tab open until `pinksight_model.zip` downloads.
5. Put `pinksight_model.zip` in this folder, next to `app.py`. Do not unzip it.

## Part 2. Put the app online

1. On https://github.com, create a new public repository called `pinksight`.
2. Choose **uploading an existing file** and drag in everything from this folder, including `pinksight_model.zip`. Press **Commit changes**.
3. On https://share.streamlit.io, sign in with GitHub. Click **Create app**, then **Yup, I have an app**. Choose the `pinksight` repository, branch `main`, main file `app.py`.
4. You get a link that works on any phone or laptop.

## Part 3. Run it on a laptop without internet

You need internet once, for the setup.

1. Install Python from https://www.python.org/downloads. On Windows, tick **Add python.exe to PATH**.
2. Open a terminal in this folder and run:

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app opens in your browser. From then on, only the second line is needed, and it works offline.

## Running the automatic checks

```
python -m pip install pytest
python -m pytest
```

## Limits to be honest about

- It judges a spot that a person has already noticed. It does not search a whole mammogram for cancer.
- It never learned what healthy breasts look like, only benign and malignant lesions.
- It learned from pictures collected in the United States and has not been tested on Kenyan patients.

## Data

Lee, R. S., Gimenez, F., Hoogi, A., Miyake, K. K., Gorovoy, M., & Rubin, D. L. (2017). A curated mammography data set for use in computer-aided detection and diagnosis research. *Scientific Data, 4*, 170177. https://doi.org/10.1038/sdata.2017.177
