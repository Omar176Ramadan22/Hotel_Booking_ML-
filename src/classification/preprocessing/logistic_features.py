"""Fold-local feature representations for the Logistic Regression experiments."""

# El file da bey3mel feature engineering lel LR 3ashan yefham relationships
# mesh linear fe el original features. El final kan Logs + Splines bas.
# Fe LR el 3ady, el decision score z = b + w1*LeadTime + w2*Requests + ...
# ya3ny el model byefred en taghyeer LeadTime yom wa7ed leeh nafs effect 3ala z.
# Bas fe el wake3, el far2 ben 1 w 10 ayam momken yeb2a mokhtalef 3an
# 100 w 109 ayam. El probability nafsha aslan nonlinear 3ashan sigmoid;
# el limitation hena en el LOG-ODDS (z) linear fel original features.
# Fa badal ma net8ayar model, nazawed transformed columns zay log(1+LeadTime)
# w spline basis. El model hayet3alem weights lel old w new columns.
# Keda el equation teb2a flexible 3ala el original input, bas el classifier
# lesa LogisticRegression, mesh polynomial tree model.
# month_name = list-like object feeh asamy el 12 months b el English.
from calendar import month_name
import numpy as np
import pandas as pd

# BaseEstimator bey5aly el custom transformer compatible ma3 sklearn
# (get_params/set_params/clone). TransformerMixin beydeena fit_transform.
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import SplineTransformer


# BookingFeatures = custom transformer lel booking inputs, mesh classifier.
# Q: Leh fe pipeline? 3ashan el learned transformations tetfit 3ala training
# fold bas, w tetapply 3ala validation/test b nafs el learned settings.
# Q: Leh class mesh function 3adeya? 3ashan fe steps me7taga tet3alem
# statistics men train w te7tafaz beeha. Example spline knots w frequencies.
# Lamma pipeline.fit te3mel fit lel transformer, sklearn yesta5dem fit_transform.
# Lamma pipeline.predict, byesta5dem transform bas. Da el far2 el mohem.
# BaseEstimator kaman yesa3ed Optuna/CV yebny clean clones lel transformer.
# BookingFeatures esm by3abar en de transformations lel booking features, mesh model.
class BookingFeatures(TransformerMixin, BaseEstimator):
    # El 3 numeric features elly hangarrab ne3melha spline basis.
    spline_columns = ["LeadTime", "StaysInWeekNights", "TotalOfSpecialRequests"]

    # El categorical/ID features elly hangarrab ne7awelha frequency encoding.
    frequency_columns = ["Country", "Agent", "Company"]

    # Dictionary: january -> 1, february -> 2 ... december -> 12.
    # enumerate starts at 0; if i betskip el empty first month_name entry.
    month_numbers = {name.lower(): i for i, name in enumerate(month_name) if i}

    # methods = tuple feha anhy transformations 3ayzeen nashaghalha.
    # Default () ya3ny no extra transformation. Neseeb parameter as is
    # 3ashan sklearn cloning/get_params yesht8alo.
    def __init__(self, methods=()):
        self.methods = methods

    # fit = learn statistics elly me7tagaha. y=None 3ashan transformer
    # de mesh supervised w mesh betesta5dem el target hena.
    # Masalan law 3andi train LeadTime = [0,10,20,30,40] w validation 500:
    # el fit hayet3alem el spline range/knots men 0..40, mesh 500.
    # Validation 500 hayet3amel ma3 el learned boundary. Law fit tani 3al validation,
    # keda el validation affected learned parameters, fa da leakage.
    # X = table of chosen input features, y = answers 0/1; mesh used in this fit.
    def fit(self, X, y=None):
        if "spline" in self.methods:
            # median_ underscore fe a5er el esm convention en da fitted attribute.
            # Median imputation abl spline 3ashan missing values matbozsh el fit.
            self.median_ = SimpleImputer(strategy="median")
           
            # X[self.spline_columns] beta5tar el 3 columns bel names beta3hom.
            # Law LeadTime = [10, missing, 30], median=20 (middle between 10 and 30).
            # fit_transform = learn median 20 THEN replace missing b 20.
            # values becomes 2D numerical matrix (rows = bookings, columns = 3).
            # El median_ object yefdal ma3ana, so new missing LeadTime -> 20,
            # mesh median el new booking/validation. Kol feature leha median lwa7daha.
            values = self.median_.fit_transform(X[self.spline_columns])

            # Spline = pieces of polynomial functions motwasleen 3and knots.
            # El LR beyesta5dem basis columns gedida, fa y2dar yet3alem curve
            # mesh straight line fe original input. Lesa linear fe coefficients.
            # n_knots=4: 4 knot positions; default uniform 3ala training range.
            # Law zawedna knots -> flexibility aktar, bas possible overfitting.
            # degree=3 -> cubic splines (smooth curves); law a2al -> absa6.
            # extrapolation="constant" -> outside training range, yesta5dem
            # boundary basis values badal ma yextend curve b values extreme.
            # include_bias=False -> yeshil redundant last basis column;
            # el LR 3ando intercept aslan. 4 knots + cubic => 5 output basis
            # columns per feature after removing the bias column.
            # Spline basis = functions B1(x), B2(x), ... kol wa7da betedi value
            # 7asab makan x. Example LeadTime=15 w LeadTime=75 hayeb2a lehom
            # different vectors of basis values, because each basis focuses on a region.
            # El LR ba3d keda yesta5dem coefficients w1..w5 lel basis columns.
            # Meaning: z = b + w_raw*x + w_log*log1p(x) + sum(wj*Bj(x)) + ...
            # Fa law effect el LeadTime different for short vs long bookings,
            # el model 3ando enough flexible terms yel2at el difference (mesh guarantee).
            # Degree=3 means cubic polynomial pieces, mesh en kol feature = x**3.
            # Cubic curves normally motwasleen smoothly at ordinary interior knots.
            # Degree=1 gives piecewise linear ramps; degree=3 more smooth/flexible.
            # With 4 knots and degree 3, n_basis=4+3-1=6, include_bias=False keeps 5.
            # 3 spline input columns * 5 = 15 additional basis columns under these settings.
            # Original lead time/weeknights/requests columns still present.
            # If all 15 inputs used: 15 original + 3 log columns + 15 spline columns
            # = 33 input columns right after BookingFeatures (before one-hot etc.).
            # Q: Leh include_bias=False? Full B-spline basis sums to 1; el LR has intercept.
            # Removing one basis avoids one exact redundant direction.
            # Constant extrapolation: e.g. after learning range 0..90, spline representation
            # of input 150 uses same boundary basis values as 90. Raw and log columns
            # can still change, so NOT that whole pipeline probability is constant.
            # Q: Law zavavna knots? More basis terms, more flexibility, possible overfit.
            # Law 2alelna awy, possible underfit. Na5tar via development CV only.
            # .fit(values) learns the knot locations/range, MESH LR coefficient training.
            self.spline_ = SplineTransformer(n_knots=4, degree=3, extrapolation="constant",
                                            include_bias=False).fit(values)

        if "frequency" in self.methods:
            # Value_counts(normalize=True) ya3ny count / total samples.
            # frequencies_ dictionary bet7faz distribution beta3 training categories.
            # Da mesh target encoding: mesh ba7seb cancellation rate lel Country.
            # Example: train 10 bookings, 6 Egypt, 3 France, 1 Italy.
            # Egypt -> 6/10=.6, France -> .3, Italy -> .1.
            # Da feature frequency, mesh chance of cancellation for Egypt (.6).
            # Because calculation doesn't look at y, da unsupervised encoding.
            # Bena7seb separately for Country, Agent, Company, not all together.
            self.frequencies_ = {
                name: self.category(X[name]).value_counts(normalize=True)
                for name in self.frequency_columns
            }

        # sklearn fit lazim yeraga3 self (el fitted object nafso).
        # ---- Tafseel lel discussion ----
        # Q: Leh return self mesh X? Fit should return transformer object,
        # 3ashan sklearn ye2dar yesta5dem el learned state ba3d keda.
        # fit prepares statistics, transform actually returns transformed table.
        return self

    # staticmethod 3ashan function ma me7tagash self aw fitted attributes.
    # Q: Leh category static? Mesh bet7tag self.methods aw self.median_,
    # kol 7agatha dependent 3ala input series bas; nafs behavior for every object.
    @staticmethod
    def category(series):
        # Ba7awel el categorical values le string, w missing -> "__missing__"
        # 3ashan ye3tabar category wa7da w yeb2a handling consistent.
        return series.astype("string").fillna("__missing__")

    # transform = taba2 el methods elly et5taret, using fitted stats law needed.
    # Ma3melsh fit tany yoom el validation/test. X original mesh han8ayaro.
    def transform(self, X):
        # X beta3 el caller may still be used by baseline/tuning workflows.
        # Law a8ayar X itself, momken azawed columns unexpectedly for later calls.
        # Fa result separate table; each result["name"] = ... adds new column if absent,
        # aw replaces same-name column if existing. El original fields mostly preserved.
        result = X.copy()

        # Domain features: engineer ma3loomat leehom ma3na fel hotel business.
        if "domain" in self.methods:
            canceled = X["PreviousCancellations"]
            completed = X["PreviousBookingsNotCanceled"]

            # Historical cancellation rate, mesh el current target.
            # +1 numerator w +2 denominator = smoothing 3ashan ma ne2semsh
            # 3ala zero w guest with no history ye5od neutral rate 0.5.
            # Law 2 cancellations w 3 non-canceled => (2+1)/(2+3+2)=3/7.
            result["history_cancel_rate"] = (canceled + 1) / (canceled + completed + 2)

            # Total number of previous bookings; ye2ool el guest history 2ad eh.
            # Example canceled=2, completed=3 => prior_booking_count=5.
            # Guest A canceled 2 out of 5 and Guest B canceled 20 out of 50,
            # rates similar but history size different. Da helps keep both signals.
            # Mesh total current bookings: both columns are history only.
            result["prior_booking_count"] = canceled + completed
            # Interaction ben 3adad el guests w weekday nights.
            # Example 3 guests x 4 weekdays = 12 guest-nights.
            # This is an engineered interaction; not 12 actual nights of the booking.
            # Lazem el input total_guests yeb2a already created in engineer_features.
            result["guest_weeknights"] = X["total_guests"] * X["StaysInWeekNights"]

        # Log transformation: de men el methods beta3 final LR.
        if "log" in self.methods:
            for name in ("LeadTime", "PreviousBookingsNotCanceled", "PreviousCancellations"):
                # log1p(x) = ln(1+x), fa log1p(0)=0 (mesh log(0) undefined).
                # clip(lower=0) ye5aly el negative counts 0; missing lesa missing.
                # Q: Leh log? 3ashan ne2alel ta2seer el large values wel skew.
                # Difference 0->10 teb2a akbar relatively men 100->110 ba3d log.
                # Da bey5aly LR yet3alem relationship mo5talefa men raw x.
                # El f-string beyzeed log_ abl el original feature name.
                # Original column LESA mawgood, mesh replaced.
                # Bosy 7aga b ar2am:
                # x=0 -> ln(1)=0; x=1 -> ln(2)=0.693; x=9 -> ln(10)=2.303;
                # x=99 -> ln(100)=4.605; x=999 -> ln(1000)=6.908.
                # Kol ma x yekbar awy, log beyzeed a2al. Values el kebeera compressed.
                # Law el raw LeadTime 0,10,100,1000, log values ~0,2.4,4.62,6.91.
                # Da mesh removal lel outliers, w mesh standardization (not zero mean).
                # clip(lower=0) transforms x=-3 to zero before log, assumption suitable for counts.
                # Law np.log(x) bas, x=0 gives -infinity. log1p(0) gives 0.
                # El loop runs 3 times, each name raw column, w f"log_{name}" makes
                # log_LeadTime, log_PreviousBookingsNotCanceled, log_PreviousCancellations.
                # Note: previous booking columns need not be all skewed equally; the chosen
                # representation was tested together rather than assuming all gains guaranteed.
                result[f"log_{name}"] = np.log1p(X[name].clip(lower=0))

        # Cycle encoding: alternative experiment lel month seasonality.
        if "cycle" in self.methods:
            # normalize text (trim spaces + lowercase), 3ashan January/january match.
            values = self.category(X["ArrivalDateMonth"]).str.strip().str.lower()
            # Law month written number use it; law name, map to month_numbers.
            # Invalid/unrecognized values momken tefdal NaN lel later imputation.
            # Law ArrivalDateMonth=" January ", str.strip/lower -> "january".
            # pd.to_numeric("january", errors="coerce") -> NaN.
            # values.map(month_numbers) -> 1; fillna uses 1 instead of NaN.
            # Law values="6", conversion succeeds -> 6; ma me7tagash map.
            # Invalid "xyz" -> NaN and map doesn't recognize it, so missing stays missing.
            # Ma feesh explicit 1..12 check in this function; assumes valid month input.
            month = pd.to_numeric(values, errors="coerce").fillna(values.map(self.month_numbers))
            # Map 12 months to angles 3ala circle; January=0 radians.
            # El circle = 360 degrees = 2*pi radians.
            # 3ashan 12 months, each step = 30 degrees (pi/6).
            # month-1 3ashan January angle zero; April 3 steps -> 90 degrees.
            # July 6 steps -> 180 degrees; December 11 -> 330 degrees.
            # December and January are 30 degrees apart on circle, not 11 months away.
            phase = 2 * np.pi * (month - 1) / 12
            # Q: Leh sin w cos? 3ashan December w January close fel circle,
            # w na7afez 3ala cyclic seasonality, mesh normal linear distance.
            # Examples: January phase=0 -> (sin=0, cos=1).
            # April phase=pi/2 -> (sin=1, cos=0).
            # July phase=pi -> (sin=0, cos=-1).
            # December phase=11*pi/6 -> (sin=-0.5, cos=0.866).
            # Leh not sin alone? Different months may share same sine; pair identifies angle.
            # El two columns let model capture smooth periodic effect. Original remains.
            result["month_sin"] = np.sin(phase).astype(float)
            result["month_cos"] = np.cos(phase).astype(float)

        # Polynomial terms: alternative way lel LR yefham curvature.
        if "poly2" in self.methods:
            for name in ("LeadTime", "StaysInWeekNights", "total_guests"):
                # x**2 adds squared feature. Law x=3, square_x=9.
                # Imagine z=b+w1*x+w2*x^2. Law x=2 then x^2=4; x=4 then x^2=16.
                # This can express curve in score, not just straight line. Coefficients are
                # still learned from train. Squared terms may magnify big values/outliers.
                # This is why scaling and validation matter. Not chosen for final LR.
                result[f"square_{name}"] = X[name] ** 2
            # Interaction: effect of lead time momken yekhtelif ma3 length of stay.            
            # Example LeadTime=20 and weeknights=5 -> 100.
            # Then score can include term wInteraction*100. Effect of LeadTime depends
            # on StaysInWeekNights rather than same effect across all stays.
            result["lead_time_x_weeknights"] = X["LeadTime"] * X["StaysInWeekNights"]

        # Splines: tany method fel final Logs + Splines configuration.
        if "spline" in self.methods:
            # Taba2 el learned median w learned knots, MESH fit tany.
            # ---- Tafseel lel discussion ----
            # Nefokka el nested call: 1) X[self.spline_columns] picks 3 raw fields.
            # 2) median_.transform fills missing by saved training medians.
            # 3) spline_.transform computes every basis function value with saved knots.
            # Output matrix 'basis': rows = bookings; approx columns = 15 for these settings.
            # Each booking has different basis values, not one label per region.
            # We do NOT fit the splines again, even if validation distribution is different.
            basis = self.spline_.transform(self.median_.transform(X[self.spline_columns]))
            # get_feature_names_out betraga3 names lel spline basis columns.
            # basis[:, index] ya3ny kol rows lel basis column de.
            # Bazeed el output columns lel result, w base features preserved.
            # Example names: LeadTime_sp_0, LeadTime_sp_1, etc.
            # enumerate gives (0, first_name), (1, second_name) ...
            # basis[:,0] = first new spline feature values for ALL bookings.
            # basis[:,1] = second new feature values for ALL bookings.
            # result[name] = vector, so each booking receives its corresponding basis values.
            # El output shape stays same row count; number of columns increases.
            # The actual values depend on fitted knots, so don't memorize numbers for basis.
            for index, name in enumerate(self.spline_.get_feature_names_out(self.spline_columns)):
                result[name] = basis[:, index]

        # Interactions: alternative experiment 3ashan el combined effects of features.
        if "interactions" in self.methods:
            # Multiply el numerical features 3ashan el LR ye2dar yefham combined effect.
            # Example LeadTime=30 and TotalOfSpecialRequests=2 -> 60.
            # This allows effect of long lead time to depend on requests. No target used,
            # assuming requests available at booking time as documented in project.
            result["lead_time_x_requests"] = X["LeadTime"] * X["TotalOfSpecialRequests"]
            for segment in ("Online TA", "Offline TA/TO", "Direct", "Groups"):
                # Boolean indicator: hal el booking men el segment da?
                # If booking MarketSegment is Direct, loop "Online TA": False,
                # loop "Offline TA/TO": False, loop "Direct": True, loop "Groups": False.
                # LeadTime=40 => four derived columns [0,0,40,0].
                # Thus different coefficients can capture different lead-time effects.
                # Unknown segment gets zero for these four, original MarketSegment stays.
                in_segment = self.category(X["MarketSegment"]).str.strip().eq(segment)
                # True -> 1 -> LeadTime; False -> 0.
                # Da yesa3ed el model yelearn lead time effect different per market segment.
                result[f"lead_time_x_{segment}"] = X["LeadTime"] * in_segment.astype(float)

            # Categorical interaction: join segment w deposit type ka new category.
            # Masalan Direct|No Deposit; later OneHotEncoder yegahhezha.
            # Example MarketSegment=Direct and DepositType=No Deposit,
            # combined value "Direct|No Deposit". This is ONE categorical feature,
            # not mathematical multiplication of text. Later OHE converts combinations
            # to indicator columns; combinations can increase dimensions/rare categories.
            result["segment_x_deposit"] = (
                self.category(X["MarketSegment"]) + "|" + self.category(X["DepositType"])
            ).astype(object)

        # Frequency encoding: replace category with its training frequency.
        if "frequency" in self.methods:
            for name, frequencies in self.frequencies_.items():
                # map yesta5dem learned frequencies; unseen category -> NaN -> 0.
                # astype(float) 3ashan numeric feature. Hena REPLACE original column
                # mesh adding column. Less dimensions bas categories same frequency
                # hateb2a identical encoded values, momken ne5sar ma3loomat.
                # Use the earlier training dictionary Egypt=.6, France=.3, Italy=.1.
                # New booking Country=France -> .3; Country=Japan not seen -> 0.
                # Even if NEW dataset mostly France, France remains .3, no data leakage.
                # Two countries with same frequency now have same numeric value; model can't
                # distinguish them by this column, so this may lose information vs OHE.
                result[name] = self.category(X[name]).map(frequencies).fillna(0).astype(float)

        # Return engineered DataFrame. Da LESA features, mesh probabilities/classes.
        # Ba3d keda el pipeline byempute/encode/scale w LR yfit/predict.
        # ---- Tafseel lel discussion ----
        # Q: El final Logs+Splines byeshaghal kol el if blocks?
        # La2, methods contains "log" and "spline" only, fa domain/cycle/poly2/
        # interactions/frequency do not execute. Other methods were trial alternatives.
        # El training wrapper uses pipeline with BookingFeatures first, then dynamically
        # selects numeric vs categorical columns, so new columns enter preprocessing.
        # Fit and transform do NOT predict cancellation; final LogisticRegression
        # learns weights later using X transformed and y, output probability via sigmoid.
        # El experiments el adeema et2arent 3ala development folds, then fixed threshold=.50.
        return result
