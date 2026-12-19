"""Original tuned Random Forest ("Final 050 / Focused 1", from branch random-forest).

Refits the locked configuration on the original 37,130 development rows. No search is run.
"""

# Da final RF (Focused 1), el parameters et5taro abl keda 3ashan ne2alel overfitting.
# Hena bna3mel refit lel saved settings, MESH Optuna aw feature selection tany.
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# Besta5dem nafs team data wel shared preprocessing/evaluation functions.
from ...config import CLEAN_DATA_PATH
from ...preprocessing.preprocessing import build_preprocessor
from ...utils import print_locked_scores, verify_team_data

# El TA taleb fixed decision threshold. Probability >= 0.50 means canceled.
# Da lel evaluation/inference, mesh parameter bey7aded el tree splits.
THRESHOLD = 0.50

# SUPPORT = folder locked gamb el file, feeh saved configuration w training roster.
SUPPORT = Path(__file__).resolve().parent / "locked"


# load_lock bete2ra el JSON w teraga3 dictionary feeh features + hyperparameters.
# Q: Leh lock? 3ashan na3eed nafs el training settings men 8eir search aw test tuning.
def load_lock():
    return json.loads((SUPPORT / "locked_configuration.json").read_text(encoding="utf-8"))


# make_pipeline betebny unfitted pipeline. X 3ashan ne3raf asamy w types el columns.
def make_pipeline(X):
    # params = saved hyperparameters (configuration, mesh learned tree weights).
    # copy 3ashan ma n8ayarsh el dictionary el asleya.
    # Fel Focused 1 elly et7afaz abl keda:
    # max_depth=12 -> limit lel depth 3ashan el tree ma teb2ash complex awy.
    # min_samples_leaf=3 -> kol leaf feha 3 samples 3al a2al.
    # min_samples_split=16 -> node me7taga 16 samples 3ashan te7awel tet2asem.
    # max_features=0.35 -> roughly 35% of encoded features per node split,
    # 3ashan el trees teb2a diverse.
    # ccp_alpha=0.00016 -> cost-complexity pruning (penalty lel tree complexity).
    # Law zawedna ccp_alpha, pruning aktar w leaves a2al; law 3aly awy underfitting.
    # Law 2alelna max_depth aw zawedna min_samples_leaf/min_samples_split,
    # complexity momken te2el, bas performance momken tenzel law zawedna awy.
    # n_estimators=100 -> 100 trees (fel locked Focused 1 elly etraage3 abl keda).
    # Zeyadet el trees momken te7asen stability, bas runtime yezeed.
    # El exact settings betet2ara men lock, mesh hardcoded fe el satr da.
    params = load_lock()["parameters"].copy()

    # JSON keys strings; ba7awel "0"/"1" le int 3ashan matches y classes.
    # class_weight={0:1,1:1.15} ya3ny canceled sample weight a3la b 15%.
    # Bey2asar 3ala weighted impurity w tree splits, mesh oversampling.
    # Law zawedna el weight momken recall ye3la w precision te2el, mesh guarantee.
    params["class_weight"] = {int(k): v for k, v in params["class_weight"].items()}

    # assert = sanity check en el saved class weights w seed sah.
    # random_state=42 lel reproducibility of bootstrap w feature sampling.
    assert params["class_weight"] == {0: 1, 1: 1.15} and params["random_state"] == 42

    # Bane3mel preprocessing bas nskip el numeric StandardScaler explicitly.
    # numeric__scaler = scaler step gowwa numeric pipeline.
    # passthrough ya3ny el numerical values te3ady ba3d imputation men 8eir scaling.
    # Q: Leh RF mesh me7tag scaling? El splits bet3tamed 3ala order beta3 el values,
    # mesh Euclidean distances aw coefficient magnitudes. OneHotEncoding wel imputation lesa mawgoodeen.
    pre = build_preprocessor(X).set_params(numeric__scaler="passthrough")

    # **params ya3ny unpack dictionary le named parameters lel RandomForestClassifier.
    # El preprocessor awel step, el model a5er step. Lesa ma 3amalnash training.
    return Pipeline([("preprocessor", pre), ("model", RandomForestClassifier(**params))])


# fit = actual training function, default dataset H2_clean.csv 7asab config.
def fit(data=CLEAN_DATA_PATH):
    lock = load_lock()

    # SHA-256 basma lel data, bat2aked en nafs exact cleaned file mesta5dam.
    # Law source et8ayar, mayenfa3sh assume el saved row indices still match.
    verify_team_data(data, lock["data_sha256"])

    # development_folds.csv feeh row_index lel original development training set.
    # Hena banesta5dem el saved rows; mesh bagarab 5 folds tany.
    indices = pd.read_csv(SUPPORT / "development_folds.csv").row_index

    # Bat2aked en 37,130 training rows w en indices distinct.
    # Da check lel roster mesh proof en el entire project mafehosh leakage.
    assert len(indices) == 37130 and indices.is_unique

    # .loc uses index labels, 3ashan ageeb nafs original rows.
    frame = pd.read_csv(data).loc[indices]

    # X = el 13 selected features men lock (before encoding).
    # y = IsCanceled, el true 0/1 labels. Feature selection already done.
    # Q: Leh 13? E7na 2alelna el candidate features bel feature selection experiments,
    # w 7afazna 3ala performance mo2bol. Hena no new selection.
    X, y = frame[lock["features"]], frame.IsCanceled

    # Construct unfitted pipeline, ba3den fit 3ala el full training set only.
    pipeline = make_pipeline(X)

    # Aham satr: fit(X,y) = el actual training.
    # El preprocessors betet3alem missing-value/encoding info men X,
    # ba3den RF betebny decision trees 3ala el transformed data w labels.
    # Q: Hal bna3mel tuning hena? La2. Final configuration fixed w fit marra wa7da.
    # El external validation/test mesh da5leen fe fit.
    pipeline.fit(X, y)
    return pipeline, X, y


# train wrapper beyreturn (fitted pipeline, X, y) men fit.
def train():
    return fit()


# Law el module etshaghal directly: train w ba3den evaluation.
# Law import, el block da mesh hayetnafaz automatically.
if __name__ == "__main__":
    # Tuple unpacking: ne5od pipeline, _ w _ ya3ny mesh me7tageen X w y hena.
    pipeline, _, _ = train()
    fields = load_lock()["features"]

    # lambda = anonymous function beta5tar nafs el input fields lel evaluation.
    # print_locked_scores = shared utility lel metrics, THRESHOLD=0.50.
    # Exact partition loading wel output metrics fe implementation beta3 el utility.
    # Q: Leh el final Focused 1 et5tar? Prior experiments 2allelet
    # train-CV maximum gap le 0.0165 w train-validation max gap le 0.0126,
    # 3ashan el generalization kan aham men zeyadet accuracy.
    # Da indicator en overfitting 2aleel, mesh guarantee en mafeesh overfitting 5ales.
    print_locked_scores("Tuned Random Forest", pipeline, SUPPORT, CLEAN_DATA_PATH,
                        lambda frame: frame[fields], THRESHOLD)
