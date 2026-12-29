# Road Accident Analysis

Analysis of road traffic accidents (RTA dataset: 12,316 accidents, 32 columns) and a model that predicts whether an accident is **Slight** or **Serious/Fatal**.

## Notebooks
1. `01_Data_Understanding_and_Cleaning`: check the data and handle missing values
2. `02_EDA`: charts and findings
3. `03_Feature_Preparation`: encode columns and split into train and test sets
4. `04_Models`: compare Logistic Regression, Decision Tree and Random Forest
5. `05_Final_Model`: final test and saved model

## Main findings
- Accidents peak around 5 PM, and Friday has the most accidents.
- "No distancing" is the most common cause of accidents.
- Darkness with no lighting has the highest share of serious or fatal accidents (28%, against about 15% in daylight).
- Collisions with pedestrians are more often serious or fatal (18%) than vehicle-to-vehicle collisions (15%).

## Model
- Serious and Fatal were combined into one class, because Fatal has only 158 cases.
- Final model: Decision Tree (max depth 6), tested once on the test set.
- Serious or Fatal class: precision 0.31, recall 0.32, F1 0.32. Overall accuracy is 78%.
- The model is weak. The columns do not describe the force of the accident (speed, impact), so it only finds about one in three serious accidents.

## Run it
Install the packages with `pip install -r requirements.txt`, then run the notebooks in order. The raw data goes in `data/raw/`.

## Structure
`data/` (raw and processed), `notebooks/`, `models/` (saved model), `outputs/`
