AIT201 | Member D | HUANG BOWEN AIT2509019 | D8 internal working copy
Provisional. Do not upload this archive as coursework. Course Description §C.2 applies to all assessed material. Check authorship of prior work too. Internal/, Report/, D8 notes and compiled tables are review aids only.

APP HANDOFF
Only Models/D5_best_classifier.joblib, the environment pins and the input contract below are needed from D for the default app. Use only trusted model files. E also needs C's actual pricing package and B's feature definitions. Data/Member_E.zip is a reduced validation fixture, NOT the app. No alternative model is required for a fixed 15% UI.

Use C's 12 engineered fields from cars_final.csv, preserving spelling, units and full precision. Add the user-entered asking price (MYR) once. The fitted D pipeline takes a pandas DataFrame ordered by pipeline.feature_names_in_.
Numeric fields in order
year, car_age, engine_size, mileage, mileage_per_year, actual_price
Categorical fields in order
brand, model, gear_type, state, brand_group, region, body_type
car_age = 2024 - year. mileage_per_year = mileage / max(car_age,1). Use B's group and region mappings. No manual encoding or scaling. Reject missing or nonfinite inputs and nonpositive prices. Unknown categories are ignored by the encoder. Flag them in the UI.
C.predict_price(car) -> estimated MYR. D pipeline.predict(frame)[0] -> Underpriced, Fair or Overpriced. Keep C's estimate outside D's frame. For a transparent rule display, compute d = (asking - estimate) / estimate before rounding. Fair includes both endpoints. Clearly label any disagreement and avoid implying a verified valuation.
For internal checking only, put Internal and C's folder containing predict_price.py on the Python import path, then use
    from predict_price import predict_price
    from deal_checker import check_deal
    result = check_deal(car, asking_rm, predict_price(car))
Returns classifier_label, reference_label and deviation. E should implement the assessed interface independently. A band selector for model predictions would require the original matching D7 models. A rule-only selector must say so.

REPRODUCTION | original sources, Windows, Python 3.13.5
Open PowerShell at the extracted Member_D_Final folder. Use a fresh virtual environment with the matching interpreter. Install the original requirements. The following prepares an isolated layout because D1, D6 and D7 read the parent of the source directory. Stop on any error.
    python -m pip install -r requirements.txt
    $work = New-Item -ItemType Directory -Path (Join-Path $PWD ('replay_' + [guid]::NewGuid()))
    Copy-Item Data\* -Destination $work.FullName
    Copy-Item Code -Destination (Join-Path $work.FullName 'Member_D') -Recurse
    Set-Location (Join-Path $work.FullName 'Member_D')
    python run_D1_D3.py
    Get-FileHash data\deal_classification_dataset_provisional.csv
Expected SHA256 8ddb650c404ed40ed3e7a136ae3d3a7cfc02b0710b813a3f842a2b45c8db8dcc
D1 checks A's clean data, B's two versions, C's prices and two archived validation files. Only cars_final.csv supplies the 12 predictors. Keep the reduced ZIP closed and preserve row order. Never bypass the hash guard.
For a future full reproduction only, in that same fresh directory
    python run_D4.py
    python run_D5.py
    python run_D6.py
    python run_D7.py
D4 checks preprocessing. D5 and D7 train models. D6 evaluates the generated D5 pipelines. Outputs land under data, results, models and figures in the replay directory. Tests depend on stage outputs. Keep this separate from original files. Some generated commentary assumes this specific snapshot. Recheck before reuse. D8 verified D1-D3 regeneration and imported later entry points without running the entire training workflow.
