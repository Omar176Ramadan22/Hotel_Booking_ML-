"""Untuned Random Forest reference pipeline."""

# Random Forest = ensemble men decision trees. Kol shagara betet3alem
# men sample random (bootstrap by default), w features random 3and kol split.
# El classifier begama3 probabilities el trees w ya5tar el class.
# Q: Leh ensemble? 3ashan ne2alel variance mo2aranatan b decision tree wa7da.

from sklearn.ensemble import RandomForestClassifier

# RANDOM_STATE = seed lel reproducibility, mesh parameter beyzeed el accuracy.
from ...config import RANDOM_STATE

# get_data betragga3 el features, labels wel saved splitting 7asab el profile.
from ...preprocessing.preprocessing import get_data

# train_baseline = shared training/evaluation function; report lel 3ard.
from ..common import report, train_baseline

# NAME = esm el model fel comparison report, mesh parameter lel algorithm.
NAME = "Random Forest"

# False ya3ny mafeesh extra scaler ba3d el encoding.
# Q: Leh RF mesh me7tag scaling? 3ashan el trees bet3tamed 3ala tarteeb el values
# w thresholds, mesh distances aw coefficient magnitudes.
# Bas da mesh byel8y el numeric scaler elly fe build_preprocessor automatically.
SCALE_ENCODED = False


# make_model betebny estimator lesa ma etdarabsh. El training fe train_baseline.
# "Untuned" ya3ny fixed reference configuration, mesh lazim sklearn defaults.
def make_model():
    # n_estimators=250 -> 250 shagara. Law zawedto momken el predictions
    # teb2a aktar stable, bas training time w memory yezeedo; mesh guarantee accuracy a3la.
    #
    # max_depth=None -> mafeesh 7ad saree7 le depth el shagara.
    # Momken el trees teb2a complex w te-overfit. Law 7atet depth a2al,
    # complexity te2el; law a2al awy momken underfitting.
    #
    # min_samples_split=2 -> el node me7taga 2 samples 3al a2al 3ashan
    # te7awel tet2asem. Law zawedto splits a2al w trees absa6.
    #
    # min_samples_leaf=2 -> kol leaf lazim yeb2a feeha 2 training samples 3al a2al.
    # Law zawedto, el tree maye7fazsh details of individual samples awy
    # w el overfitting momken ye2el. Law zawedto awy momken underfitting.
    #
    # Q: Far2 split w leaf? split = minimum abl ma a2asem el node.
    # leaf = minimum samples fel goz2 el nehaye2y ba3d el split.
    #
    # max_features="sqrt" -> 3and kol node split, el tree betcheck randomly
    # subset 7agmoh ta2reeban sqrt(3adad encoded features).
    # Da bey5aly el trees more diverse w momken ye2alel correlation benhom.
    # Law zawedto el trees hayeb2alha options aktar, bas momken yeb2o more similar.
    #
    # class_weight=None -> mafeesh extra class weights (normal defaults).
    # Law zawedna weight lel canceled class, el splits ya5doha aham,
    # momken recall ye3la bas precision te2el.
    #
    # random_state controls random choices zay bootstrap w feature sampling.
    # n_jobs=1 -> CPU worker wa7ed. -1 -> kol available CPU workers,
    # yesa3ed fel runtime, mesh hyperparameter beta3 learning quality.
    return RandomForestClassifier(
        n_estimators=250, max_depth=None, min_samples_split=2,
        min_samples_leaf=2, max_features="sqrt", class_weight=None,
        random_state=RANDOM_STATE, n_jobs=1,
    )


# train betgama3 esm el model, estimator, scaling option, w data.
# get_data("random_forest") = profile mo3ayan lel features wel grouping.
# Fel preprocessing file el profile da kan byestab3ed TotalOfSpecialRequests.
# Fa matla5batish el baseline da ma3 final Focused 1 elly kan feeh el feature de.
# Lazem nebose 3ala final training code 3ashan ne3raf el exact final features.
def train():
    return train_baseline(NAME, make_model(), SCALE_ENCODED, data=get_data("random_forest"))


# Law shaghala el module directly, nadey train() w a3rad el result bel report.
# Law import men file tany, el block da mesh hayetnafaz automatically.
if __name__ == "__main__":
    report(train())
