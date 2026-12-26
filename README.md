# Land-cover classification with Sentinel-2

A Random Forest that separates forest, grassland, shrubland and artificial surfaces, and a look at how easily its score can be inflated.

![Satellite image, reference map and prediction](docs/maps.png)

## Main result

| Validation | Accuracy | Macro F1 |
|---|---|---|
| Always answer "forest" | 0.765 | 0.217 |
| Random split of pixels | 0.940 | 0.775 |
| **Spatial blocks** | **0.919** | **0.655** |

**The honest score is the last one.** Neighbouring pixels look alike, so a random split tests the model on pixels almost identical to those it trained on. Spatial validation keeps whole blocks of 200 × 200 metres apart.

Accuracy also hides a problem. Forest covers 77% of the area, so a model that learns nothing already reaches 0.765. Macro F1 gives every class the same weight.

## Where it fails

Shrubland is the weak class: only 18% is recognised, and half is confused with forest. Roads narrower than a 10-metre pixel are partly lost in the surrounding grass.

![Confusion matrix](docs/confusion.png)

## Method

1. Take 68 Sentinel-2 images from July 2015 to December 2017 and remove clouds pixel by pixel.
2. Build one median image per season, because vegetation changes through the year.
3. Use 10 bands plus NDVI, NDWI and NDBI for each season: 52 features.
4. Train a Random Forest with balanced classes.
5. Compare a random split with spatial blocks.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows. On macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py
python -m pytest
```

The seasonal images are included. `python prepare_data.py` rebuilds them from the source.

## Data and limitations

Images and labels: sample patch from [eo-learn](https://github.com/sentinel-hub/eo-learn), MIT licence. Contains modified Copernicus Sentinel data 2015–2017.

- The study area is one square kilometre in Slovenia. The model is a method demonstration and would need new training data elsewhere.
- Cultivated land has only 11 pixels, so it was left out.
- The images are not corrected for the atmosphere.

Next step: apply the same validation to an area in Colombia.

Developed with AI assistance.
