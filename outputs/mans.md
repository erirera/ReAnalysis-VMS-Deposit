# Camp-Scale Machine Learning Prospectivity Mapping of VMS Deposits in the Bathurst Mining Camp, New Brunswick: Integrating Geophysical Derivatives, Multi-Element Till Geochemistry, and Geologically Constrained Class Labels

*Draft based on the completed core-feature analyses. Data-source citations,
geological references, software citations and journal-specific formatting
remain to be added and checked before submission. Numerical summaries and
supporting files are linked in the source note at the end.*

## Abstract

Exploration for concealed volcanogenic massive sulphide (VMS) deposits
requires integrated geoscience data and careful spatial validation. This
study evaluates camp-scale VMS prospectivity in the Bathurst Mining Camp,
New Brunswick, using regional geophysical, till-geochemical, geological and
structural data. The labelled dataset comprises 45 known deposits and 83
drillholes assigned negative labels. Random Forest (RF) and XGBoost
models were assessed using five spatial folds and a limited nested
hyperparameter search. The integrated models used 45 predictors, including
11 core till elements and eight derived multivariate geochemical variables.
Fixed-model negative-label and geochemical-availability sensitivities were
conducted separately from nested-tuned assessments of four negative-label
strategies under primary spatial and geographic easting folds. For each strategy and
fold scheme, five classifier-input configurations were compared:
geophysics, geochemistry, geology/structure, geophysics plus geochemistry,
and all three combined. Scenario 1 used reviewed drillhole negatives
and is the primary baseline; its spatial-fold integrated models are the
primary assessment. Scenario 2 replaced the reviewed negatives with cosine-dissimilar
grid cells; Scenario 3 replaced them with complete-case
Mahalanobis-distant cells; and Scenario 4 combined reviewed drillholes with
Mahalanobis-distant cells. Nested-tuned full-data RF and XGBoost fits for
each strategy were interpreted using SHAP and used to produce per-model
target layers.
Generated negatives were selected using training deposits and all 45
predictors and excluded from held-out easting bands; they are proxy labels,
not confirmed barren sites. Within each split, the same selections were used
across configurations, so reduced models remained dependent on omitted
predictors through negative selection.

Mean spatial-fold ROC-AUC for the integrated models was 0.573 for RF and
0.595 for XGBoost, with fold ranges of 0.110–0.744 and 0.143–0.810,
respectively. The highest mean predictor-configuration ROC-AUC varied by
strategy, fold scheme and classifier. Across these comparisons, combining
geophysics and geochemistry did not consistently improve mean ROC-AUC over
geophysics alone.
At the top 10%, 20% and 30%
of five fold-specific maps, held-out deposit capture was 20.0%, 40.0% and
53.3% for RF, and 11.1%, 31.1% and 46.7% for XGBoost, respectively.
For Scenarios 1–4, mean nested-tuned ROC-AUC values for RF/XGBoost were
0.573/0.595, 0.506/0.557, 0.571/0.551 and 0.609/0.519, respectively,
under the primary spatial folds, and 0.711/0.703, 0.603/0.602,
0.654/0.707 and 0.703/0.680 under easting folds. At the nominal top 20%
area cutoff, pooled held-out capture for the same scenarios was
40.0%/31.1%, 42.2%/51.1%, 51.1%/44.4% and 48.9%/48.9% for RF/XGBoost
under the primary folds, and 60.0%/53.3%, 60.0%/60.0%, 66.7%/71.1% and
62.2%/55.6% under easting folds. These estimates are not directly comparable
across fold schemes because the geographic partitions differ and easting
folds do not enforce a 5 km training-to-validation separation. The
nested-tuned full-data Scenario 3 SHAP rankings placed interpolated zinc
first for both models; Scenario 1 reproduced the primary models' settings
and SHAP rankings.
Intersections of the primary final models' top 10%, 20% and 30% areas covered
257.14, 552.53 and 880.32 km², or 6.60%, 14.19% and 22.61% of the study
area, respectively. Applying alternative minimum-area and distance filters
to the primary shortlist yielded between zero and 30 zones per scenario.
Top-10%, top-20% and top-30% individual-model target layers were generated
for all four full-data strategies.

Target zones require geological review and verification.
The results demonstrate an exploratory framework for integrating regional
data and organizing exploration follow-up, rather than independently
verified discoveries. Full-survey geochemical preprocessing shared
predictor information across folds, although no direct use of held-out
class labels in classifier fitting was identified. Interpretation depends
on survey availability at prediction time. Small, previously inspected
folds, spatial dependence and negative-label uncertainty further limit
generalization. Final-map scores are uncalibrated, and feature importance
does not establish causation. Future work should assess fold-isolated
processing where appropriate and evaluate prioritized targets using
independent deposit or drilling outcomes.

**Keywords:** Mineral prospectivity mapping; Volcanogenic massive sulphide;
Bathurst Mining Camp; Machine learning; negative labels; Till geochemistry; Spatial
cross-validation.

## Highlights

- Integrates geophysical, till-geochemical, geological and structural predictors across a 3,893 km² study area.
- Spatial validation produced mean RF and XGBoost ROC-AUC values of 0.573 and 0.595.
- Combined predictor groups did not consistently outperform geophysics alone.
- Shared top-ranked areas cover 6.60%, 14.19% and 22.61% of the study area at the 10%, 20% and 30% thresholds.
- Final targets require geological review and independent validation.

## 1. Introduction

Volcanogenic massive sulphide (VMS) deposits are important sources of base
metals, including copper, zinc and lead, and may contain associated
precious metals such as gold and silver (Franklin et al., 2005; Galley
et al., 2007). Several commodities relevant to VMS exploration, including
copper and zinc, appear on Canada's critical minerals list (Natural
Resources Canada, 2024). In mature mining districts, exploration must
consider mineralization that is not readily expressed at surface,
including systems concealed by geological or glacial cover. Regional
geophysical and geochemical datasets can provide complementary evidence
for prioritizing such areas, although neither is uniquely diagnostic of
VMS mineralization.

The Bathurst Mining Camp (BMC) of northern New Brunswick, Canada, is a
major VMS district with a long history of base-metal exploration and
production. Its volcanic and sedimentary successions host numerous known
massive sulphide deposits, including Brunswick No. 12, and have been
affected by substantial deformation. The presence of glacial deposits,
together with geological and structural complexity, can obscure or
complicate the surface expression of mineralization (McCutcheon and Walker,
2019). The camp also benefits from extensive geological, geophysical and
geochemical datasets assembled through decades of exploration and regional
study. Ugalde et al. (2019), for example, integrated regional geophysical
data and modelling to investigate camp-scale geological structure and its
exploration implications. These earlier efforts provide an important
foundation for further assessment rather than an absence of previous
regional integration.

Machine learning (ML) offers a framework for mineral prospectivity mapping
(MPM) in which diverse spatial predictors can be combined to identify
patterns associated with known mineralization (Carranza and Laborte,
2015). In the BMC, Parsa et al. (2023) demonstrated the application of
ML-based prospectivity mapping to volcanic-hosted massive sulphide
deposits using an ensemble regularized-regression approach and EXTECH II
airborne magnetic, radiometric and electromagnetic data, till geochemistry
and bedrock geology. Their study focused on the northeastern Brunswick
Belt and used three till-geochemistry elements: Pb, Zn and Cu. They
included apparent conductivity as a predictor but noted that, in the
eastern part of their study area, conductive Carboniferous sedimentary
rocks could obscure electromagnetic anomalies associated with deeper
mineralization. Because of this concern, electromagnetic data were excluded
from the predictors used in the present study; their contribution was
therefore not evaluated. Building on that work and other regional studies, this
study uses publicly available geoscience
data, alongside reviewed deposit and drillhole labels, to assess a broader
camp-scale area. It examines predictor-group performance and label
sensitivity and develops target screens for geological review. This is a
complementary assessment, not a direct performance comparison with Parsa
et al. (2023): the datasets, modelling and evaluation designs differ. The
availability of additional predictors does not by itself establish improved
prediction, and model performance must be evaluated rather than assumed.

Geophysical and geochemical data capture different aspects of the
exploration environment. Magnetic, gravity and radiometric measurements
and their derivatives can help delineate physical-property contrasts,
lithological boundaries and regional structures. Their responses may also
reflect geological features unrelated to mineralization, and derivatives
can be sensitive to data quality and processing. Till geochemistry can
record multielement dispersion associated with VMS systems, but observed
patterns may be influenced by source lithology, glacial transport,
sampling density and analytical limitations (McClenaghan and Peter, 2013).
Combining these datasets offers a means of examining complementary
evidence, while requiring care in the interpretation of interpolated
surfaces and correlated predictors.

Geochemical interpretation also involves the relationships among
elements. Compositional data analysis uses log-ratios to describe relative
variation among components and can help address challenges associated with
interpreting constrained multivariate data (Aitchison, 1986). Individual
elements and multivariate summaries may nevertheless represent different
features of a geochemical dataset. In this study, the available till
database includes 17 elements, whereas the principal analyses retain 11
core elements and eight multivariate predictors derived from those elements.
The six sparser elements are excluded from these core-feature models.
This distinction allows the analysis to consider individual-element and
multielement information without implying that all 17 elements contribute
to the final maps.

A further challenge is the definition of negative labels. Known VMS
deposits provide positive training examples, but the absence of a known
deposit does not demonstrate that mineralization is absent. Drillholes
interpreted as non-VMS provide useful geological evidence, yet their
tested intervals and locations cannot establish absence throughout the
surrounding ground. The distribution and selection of these negative labels
may therefore influence model results. This study characterizes the
negative-label sample and examines sensitivity to hypothetical removal and
to alternative selection of training negatives. One alternative adapts the
dissimilarity-based selection approach of Parsa and Cumani (2025) to the
Bathurst data; the resulting comparison is exploratory rather than a direct
replication.

Spatial dependence is an additional concern in evaluating predictive
models. Nearby locations can share geological and geophysical
characteristics, so randomly separated training and validation samples may
give overly optimistic estimates for some spatial prediction tasks (Roberts
et al., 2017). Spatially separated validation can help examine geographic
variation in model performance, but its interpretation remains conditional
on the folds, the available data and preprocessing. In particular,
full-survey interpolation and geochemical transformations differ from a
setting in which validation-region survey data are unavailable. For
exploration, predictive metrics should also be considered alongside the
proportion of mapped area selected for follow-up. Neither a high training
capture rate nor agreement between models constitutes independent
validation.

Against this background, this study presents a camp-scale ML assessment of
VMS prospectivity across the BMC by integrating regional geophysical
derivatives, multi-element till geochemistry, mapped geology, structural
information and reviewed class labels. Specifically, the study seeks to:
(1) evaluate the contribution of combining geophysical and till-geochemical
indicators to VMS prospectivity prediction; (2) identify variables on which
model predictions rely; (3) characterize the geological distribution of
negative labels and assess model sensitivity to their removal and
alternative selection strategies; and
(4) develop a practical framework for prioritizing exploration targets at
the camp scale. Random Forest and XGBoost are evaluated using spatial folds,
and final models fitted to all labelled locations are used to produce
exploratory prospectivity maps and shared target screens. Feature-importance
and SHAP analyses aid interpretation of model behaviour, not the
establishment of causal relationships. The resulting framework is intended
to support geological review and further testing; independent validation
and transferability to other districts remain future work.

## 2. Regional Geological Setting

### 2.1. Tectonic and Stratigraphic Framework

The Bathurst Mining Camp (BMC) lies in the northern Appalachian Orogen of
New Brunswick, Canada, and includes rocks assigned to the Gander and
Dunnage tectonostratigraphic zones. Its geological evolution is associated with the
Tetagouche–Exploits back-arc basin, which developed during rifting of the
Popelogan arc along the Ganderian margin (Rogers and van Staal, 2003; van
Staal et al., 2003). Subsequent Appalachian deformation and basin closure,
including effects of the Taconic, Salinic and Acadian orogenic events,
folded, faulted and juxtaposed volcanic and sedimentary successions
(Goodfellow and McCutcheon, 2003; van Staal et al., 2003).

Middle Ordovician volcanic and sedimentary assemblages are prominent in
the camp. The Tetagouche Group occupies much of its central area and hosts
major VMS deposits, including Brunswick No. 12 and Brunswick No. 6. It
includes the felsic volcaniclastic rocks and tuffs of the Nepisiguit Falls
Formation and the predominantly rhyolitic flows and associated
hyaloclastites of the Flat Landing Brook Formation. The California
Lake Group extends across the northern part of the camp and hosts
additional deposits, including Caribou and Restigouche. Its Boucher Brook
Formation includes volcanic and sedimentary rocks, including basalt,
shale and chert (Goodfellow, 2007; van Staal et al., 2003).

The older Miramichi Group comprises sandstone, shale and related
sedimentary rocks deposited along the Ganderian continental margin before
back-arc development. Other regional units include the Fournier and
Sheephouse Brook groups, the Upsalquitch
Gabbro, granitic intrusions and younger Silurian–Carboniferous volcanic
and sedimentary rocks. Faulting and tectonic juxtaposition have modified
the original basin architecture, affecting the present distribution and
exposure of VMS-hosting lithologies (van Staal et al., 2003).

### 2.2. VMS Deposit Characteristics and Hydrothermal Alteration

BMC deposits are commonly associated with bimodal volcanic and
siliciclastic successions and are broadly classified within the
bimodal-siliciclastic VMS subtype (Franklin et al., 2005; Galley et al.,
2007). Mineralization occurs principally within the Tetagouche and
California Lake groups, commonly near contacts between felsic volcanic
and sedimentary units. Deposits typically contain stratiform massive
sulphide lenses and underlying discordant feeder or stockwork zones.
Massive sulphides commonly include pyrite, sphalerite and galena, with
variable chalcopyrite and associated silver and gold. Stockworks may
contain quartz, chlorite and pyrite; associated jasperous or magnetite-rich
iron formations can
provide additional evidence of submarine hydrothermal activity
(Goodfellow, 2007).

Hydrothermal alteration can extend beyond the mineralized lenses. Proximal
quartz–chlorite–pyrite assemblages may grade outward into sericite-,
carbonate- and pyrite-bearing alteration, with variations reflecting
fluid properties, fluid–rock interaction and host-rock characteristics.
These mineralogical and geochemical changes can provide exploration
vectors, although deformation and metamorphism may modify their expression
(Goodfellow, 2007). Potassium enrichment or depletion and variations in
radiometric element concentrations, including potassium and thorium, may
also provide indirect evidence of alteration where geological and survey
conditions are suitable (Shives et al., 1997; Shives et al., 2003).

### 2.3. Structural Framework and Exploration Implications

Thrust faults, folds and subsidiary brittle structures dissect and
juxtapose the Ordovician successions of the BMC. Multiple phases of
Appalachian deformation and regional metamorphism, predominantly under
greenschist-facies conditions, have modified the geometry and spatial
relationships of VMS systems. Thrusting and nappe
emplacement repeated and juxtaposed favourable stratigraphic units, while
later folding and faulting further complicated their continuity (Rogers
and van Staal, 2003; van Staal et al., 2003).

These processes influenced the present preservation, exposure and
distribution of deposits and their host sequences. Spatial associations
between mineral occurrences and major structural corridors do not
necessarily indicate that mapped structures controlled deposit formation;
they may also reflect basin architecture, later deformation, preservation
and differential exposure.

Structural repetition and displacement can obscure primary stratigraphic
relationships and complicate exploration beneath geological or glacial
cover. Regional geophysical data can help delineate lithological contrasts,
structural discontinuities and physical-property variations, while
geochemistry provides complementary evidence of possible
mineralization-related dispersion (Parkhill and Doiron, 2003; Thomas et
al., 2000). Integrating these datasets within the regional geological
framework supports the assessment of prospectivity and the identification
of areas for further investigation.

## 3. Methods

**Data inventory and use.** The analysis began with the geoscience and
label datasets available within the defined Bathurst study boundary. Counts
below refer to the study-specific input layers used in this workflow; they
are not estimates of all geoscience data or drillholes available for the
region.

**Table 1.** Study data inventory and use in the prospectivity assessment.

| Study input | Available data | Use in this assessment |
|---|---|---|
| Study boundary | One polygon; 3,893.33 km² | Defined the common 100 m analysis grid and study area. |
| Geophysics | 11 supplied gravity, magnetic and radiometric raster layers | Aligned to the common grid; seven additional derivatives were retained with the 11 supplied layers as 18 model predictors. |
| Mapped geology | 137 geological-map features | Used to construct geological indicators and describe labelled locations and target zones. |
| Geological contacts and faults | 400 contact features and 535 fault features | Used to construct distance and fault-density predictors and provide structural context. |
| Till geochemistry | 1,981 station records with 17 available elements | Used to construct individual-element surfaces and core-element PCA and factor-analysis predictors. |
| Known VMS deposits | 45 labelled locations | Used as positive labels in spatial assessment and final-model training. |
| Reviewed drillholes | 83 drillholes interpreted as non-VMS | Used as negative labels in spatial assessment and final-model training. |
| Mineral occurrences | 274 mapped occurrence records | Used for contextual review of selected target zones, not added as training labels or treated as an independent test. |

Four negative-label scenarios were evaluated. Scenario 1 used reviewed
drillholes as training negatives and forms the primary baseline. Scenario 2
replaced them with grid cells selected for low cosine similarity to training
deposits. Scenario 3 replaced them with complete-case grid cells selected
for high Mahalanobis distance from the training-deposit distribution.
Scenario 4 combined the reviewed training negatives with an equal number
of Mahalanobis-selected cells. Scenarios 2 and 3 matched the number of
reviewed negatives available in the relevant training split; Scenario 4
therefore doubled that number. Generated cells are proxy negatives, not
confirmed unmineralized locations. Their selection and validation rules are
described in Section 3.4.

The supplied geophysical data comprised four gravity grids (`gra_rtz_bmc`,
`gra_txz_bmc`, `gra_tyz_bmc` and `gra_tzz_bmc`), one magnetic grid
(`mag_rmi_bmc`), and six radiometric grids representing K, Th, U and the
Th/K, U/K and U/Th ratios. The supplied `gra_tzz_bmc` grid represented the
gravity first vertical derivative, so it was not generated separately.
Seven derivative rasters were generated:
horizontal gradient, tilt angle and analytical signal for gravity; and
first vertical derivative, horizontal gradient, tilt angle and analytical
signal for magnetics.
Integer-coded geology and the nearest-till-station distance raster were
also excluded from the predictor manifest: geology was represented by
derived indicators, while nearest-station distance served as a
quality-control layer. These omissions concern predictor representation,
not the removal of the underlying geological or station data.

The initial predictor dataset contained 51 variables: 18 geophysical,
eight geological/structural, 17 individual-element geochemical surfaces
and eight PCA/FA predictors derived from the 11 core elements. The earlier
17-element models retained all individual-element surfaces. After coverage
review, the six sparser elements (Bi, Cd, In, Mn, Sn and Tl) were set aside
as individual predictors for the principal core-feature analyses. Their
lower station availability and shorter interpolation support resulted in
substantial mapped missingness. The retained set therefore contained 45
predictors: the same 26 geophysical and geological/structural variables,
11 core-element surfaces and eight core-derived PCA/FA predictors.
The six elements were not included in those PCA/FA fits; setting them aside
does not establish that they are geologically uninformative. Section 3.2
details this selection and preprocessing.

All 128 labelled locations remained in the study dataset. They were divided
into training and held-out locations within each spatial fold for internal
assessment, and all 128 were subsequently used to train the final maps.
For the separate sensitivity experiments, training negatives were removed
or replaced or supplemented by generated grid-cell negatives, or
validation-region till stations were temporarily withheld, as described in
Section 3.4. These experimental scenarios did not replace the primary
full-data models. The 274 occurrence records were kept for
target context rather than automatically assigned as VMS labels because
their deposit types and independence require verification. The inspected
occurrence records do not constitute an independent validation set.

```mermaid
flowchart TD
    G["Geophysics<br/>Gravity, magnetic, radiometric and derivatives"]
    T["Till geochemistry<br/>17 available elements; 11 core elements selected"]
    H["Geology and structure<br/>Mapped units, contacts and faults"]
    L["Reviewed labels<br/>45 deposits and 83 negative labels"]

    G --> P["Prepare 45 predictors on the 100 m grid<br/>18 geophysical + 8 geological/structural + 19 geochemical"]
    T --> P
    H --> P
    P --> D["Sample predictors at 128 labelled locations"]
    L --> D

    D --> NS["Four training-negative strategies<br/>1: reviewed drillholes (primary baseline)<br/>2: cosine-dissimilar proxy cells<br/>3: Mahalanobis-distant proxy cells<br/>4: reviewed + Mahalanobis proxy cells"]
    P --> NS
    NS --> FC["Fixed-model scenario sensitivity<br/>Scenario 1: reviewed-label baseline<br/>Primary spatial and easting folds<br/>10 generated selections per split for Scenarios 2-4"]
    NS --> FX["Separate fixed-model full-data fits<br/>All four strategies; RF and XGBoost<br/>One full-data selection per applicable strategy"]
    FX --> FH["Fixed-model SHAP<br/>Training-sample explanations, not validation"]
    NS --> NC["Nested-tuned scenario assessment<br/>5 primary spatial or 5 easting outer folds<br/>Easting: no 5 km label separation<br/>4 inner spatial tuning folds; RF and XGBoost<br/>One generated selection per split for Scenarios 2-4"]
    FC ~~~ NC
    FH ~~~ NC
    NC --> NE["Integrated 45-predictor comparison<br/>Held-out ROC-AUC, average precision<br/>and deposit capture at top 10%, 20%, 30%<br/>Scenario 1 spatial is primary"]
    NC --> PG["Nested predictor-group comparison<br/>All four strategies; both fold schemes<br/>Geophysics, geochemistry, geology/structure,<br/>geophysics + geochemistry, integrated<br/>Tune each configuration separately<br/>Shared split-specific proxy selections<br/>based on all 45 predictors in Scenarios 2-4"]
    NC --> PI["Held-out permutation importance<br/>Primary spatial Scenario 1 integrated models"]
    NS --> NT["Separate full-data tuning and refit<br/>4 inner folds defined from 128 labels<br/>Not an outer-fold model<br/>Scenario 1: primary final RF and XGBoost"]
    NE -. "Inspected primary results<br/>informed development choices" .-> NT
    NT --> NM["Full-study RF and XGBoost maps<br/>All four strategies; uncalibrated scores"]
    NT --> NH["Nested-tuned top-10-feature SHAP<br/>Training-sample explanations, not validation"]
    NM --> NZ["Per-model target layers<br/>All four strategies; top 10%, 20% and 30%"]
    NZ --> Z["Primary Scenario 1 full-data maps<br/>Intersect RF and XGBoost high-score areas<br/>Filter shared top-10% zones for shortlist"]

    D --> NR["Negative-label removal sensitivity<br/>Scenario 1 reviewed labels as baseline<br/>Fixed models; 10% and 20% removed<br/>10 repetitions per rate"]
    D --> GC["Geochemical-availability sensitivity<br/>Scenario 1 reviewed labels; fixed models<br/>Withhold validation-region stations<br/>Rebuild geochemical predictors"]
    T --> GC

    PG --> I["Integrate results and limitations<br/>Interpret performance, sensitivities and exploratory targets"]
    NE --> I
    PI --> I
    NH --> I
    FH --> I
    NZ --> I
    FC --> I
    NR --> I
    GC --> I
    Z --> I
    I --> FUT["Further studies<br/>Independent validation and geological follow-up"]
```

**Figure 1.** Overview of the camp-scale prospectivity workflow. Primary
spatial analyses use full-survey geochemical features; the separate
station-withheld sensitivity experiment rebuilds them using permitted
stations. The nested scenario assessment compares all four strategies under
both outer-fold schemes; Scenario 1 is the reviewed-label baseline in each.
Scenario 1 under the primary spatial folds is the primary integrated
assessment, whereas Scenario 1 under easting folds is an alternative
evaluation of the same label strategy. The five-configuration comparison
separately tunes geophysics, geochemistry, geology/structure, geophysics
plus geochemistry, and the integrated set for each strategy and fold
scheme. The integrated configuration is the same assessment represented
in the held-out scenario comparison, not a second independent experiment.
Only the integrated scenario models were used for the illustrated held-out
deposit-capture and final-map outputs. The spatial and easting outer-fold
models provide alternative assessments; neither set of outer-fold models
produced the primary shortlist. Separately, each strategy's final RF and
XGBoost models are tuned using four folds defined from all 128 labels and
refitted to its own full-data training sample, not copied or averaged from
the outer-fold models. Scenario 1's full-data RF and XGBoost score maps are
identical across the two fold-scheme runs. The primary shared zones were
derived from those full-data maps, and their shared top-10% zones were
filtered to produce the shortlist. Identical final maps do not make the two
outer-fold assessments independent validations of the shortlist.

Fixed-model sensitivity and SHAP are presented first but are separate from,
and are not inputs to, the nested-tuned analysis.
Fixed-model Scenario 1 retains the primary reviewed-label strategy but is
not the primary nested-tuned model. Predictor-group and station-availability
analyses address different questions: the predictor-group comparison covers
all four strategies under both fold schemes, whereas station availability
uses reviewed labels. Removal sensitivity starts from the reviewed labels
and removes a subset. In Scenarios 2–4, each split's generated-negative
selection was made using all 45 predictors and reused across configurations,
even for models fitted to fewer predictors. Thus, the comparison does not
isolate complete pipelines from the omitted predictors.
Fixed-model scenario sensitivity uses ten selections per split for
Scenarios 2–4; nested tuning uses one. Fixed full-data fits also use one
selection per applicable strategy. Dashed feedback indicates that inspected
primary results informed development choices. Generated proxy negatives do
not establish absence of mineralization. Easting folds do not enforce the
primary folds' 5 km training-to-validation separation. Previously inspected
folds, training-sample SHAP and training-map targets do not constitute
independent validation.

The analytical branches in Figure 1 address related but distinct
questions using the same study datasets. The nested assessment examines
predictions for labelled locations omitted from each fold's model training.
Fixed-model sensitivity analyses examine hypothetical negative-label
removal or selection, spatial partition and geochemical station
availability. Separate full-data tuning produces the primary and other
scenario maps; the primary maps are the Scenario 1 RF and XGBoost fits, not
maps produced by either outer-fold assessment.
Fixed-model full-data fits and their SHAP explanations are retained for all
four strategies and do not replace the nested-tuned maps.

The branches are brought together during interpretation. Fixed-model
sensitivity outputs qualify conclusions about label selection and data
availability. The primary spatial and easting nested assessments use
different outer partitions, while full-data tuning is shared across fold
schemes. Spatial results provide internal assessments of ranking and feature
reliance; final-map explanations and target screens
describe fitted full-data models. Their joint interpretation informs the
discussion of limitations and priorities for further studies, but does not
create an independent validation dataset.

### 3.1. Study area and spatial data

The study assessed volcanogenic massive sulphide (VMS) prospectivity across
the Bathurst Mining Camp, New Brunswick, Canada. The study boundary covered
3,893.33 km² and was represented by 389,333 grid cells at 100 m resolution
in NAD83(CSRS) / New Brunswick Stereographic coordinates (EPSG:2953).
Regional geophysical data, till geochemistry, mapped geology and structural
information were aligned to this grid. Predictor values were sampled at
the grid cells containing labelled locations.

The labelled dataset comprised 45 known VMS deposit locations and 83
drillholes interpreted as non-VMS on the basis of reviewed drill logs and
reported mineralization. The latter were assigned **negative labels**,
not definitive evidence that the surrounding ground or untested intervals
lacked VMS mineralization. The 45:83 sample ratio reflects the available
labelled locations rather than the prevalence of VMS deposits across the
study area.

### 3.2. Predictor preparation

The integrated model used 45 predictors: 18 geophysical variables, eight
geological or structural variables, and 19 geochemical variables. The
geophysical group included gravity, magnetic and radiometric data and
derivatives. Geological and structural predictors included mapped-unit
indicators, fault density, and distances to faults and geological contacts.

The available till dataset contained 1,981 station records and 17 elements.
Element coverage was assessed before selecting the geochemical predictors
for the principal analyses. Eleven core elements (Ag, As, Ba, Co, Cu, Fe,
Mo, Ni, Pb, Sb and Zn) each had reported values at at least 87.1% of
stations. The remaining six elements (Bi, Cd, In, Mn, Sn and Tl) had
reported values at 39.6–79.3% of stations.

Preliminary individual-element surfaces were constructed for all 17
elements. To limit long-distance extrapolation, interpolation of the six
sparser elements was restricted to a maximum Euclidean search distance of
3.5 km, compared with 5 km for the core elements. In the resulting
full-survey rasters, 57.4% of study cells lacked at least one of the six
sparse-element predictors. This difference in coverage reflects both
station availability and the different search distances. The six elements
were excluded from the principal core-feature models to reduce reliance on
sparse-element imputation and align the individual-element predictors with
the composition used for PCA and factor analysis. Their exclusion was a
coverage and preprocessing decision, not a conclusion that they lack
geological relevance.

Nonpositive element values were replaced by half the smallest positive value
for the corresponding element. The resulting concentrations were
transformed to log10 space and interpolated using isotropic
inverse-distance weighting with power 2 and up to 12 nearest valid stations.
The principal analyses used the 11 core-element surfaces with the 5 km
search distance.

To represent multivariate geochemical patterns, complete core-element
compositions were subjected to a centred log-ratio transformation and
standardization. Principal component analysis (PCA) and factor analysis
were fitted to the 1,724 complete core-element station compositions after
the replacement described above, without imputing the six sparse elements.
Reported zeros replaced for this analysis should not be interpreted as
confirmed detections. To project the fitted models onto the grid, each
interpolated log10 element value was first back-transformed by raising 10
to that value. At each cell with all 11 core-element values, the natural
logarithm of each back-transformed value was centred by subtracting the
mean of the 11 natural-log values for that cell. The resulting CLR values
were standardized using the element-specific means and standard
deviations fitted to the CLR-transformed station compositions. The
previously fitted PCA and factor-analysis models were then applied to
these standardized grid values to obtain four component scores and four
factor scores per cell. These eight derived layers, together with the 11
individual-element layers, formed the 19 geochemical predictors.
Interpolation and geochemical transformations
were fitted using the full available survey for the primary analyses. In
the resulting full-survey core rasters, all 19 geochemical predictors were
present at every study cell; this reflects interpolated coverage, not direct
sampling at every cell.

### 3.3. Models, spatial validation and predictor-group comparison

**Primary spatial folds.** Random Forest (RF) and extreme gradient boosting
(XGBoost) classifiers were assessed using five primary outer folds
constructed from location coordinates while keeping connected clusters
within 5 km in the same fold. The numbers of deposit and negative-label
locations in the five validation folds were 3/14, 3/13, 7/13, 18/18 and
14/25, respectively. These folds were examined during development and were
not retained as an untouched independent test.

**Suggested caption for the spatial-fold overlay (figure number to be
assigned):** Spatial distribution of the five outer validation folds
overlaid on the final prospectivity map. Labelled locations retain their
actual validation-fold assignments. The polygon boundaries are
illustrative: each 100 m study-grid cell was assigned to the fold of its
nearest labelled location after validation. The polygons were not used to
define the folds or train and validate the models. The final prospectivity
map was produced by a model fitted to all labelled locations.

**Geographic easting-quantile folds.** As an alternative evaluation, the
128 labelled locations were divided into five west-to-east bands using the
20th, 40th, 60th and 80th percentiles of their easting coordinates as
boundaries. Locations tied at a boundary were assigned to the lower-easting
band. Each band was held out once, with the labelled locations in the other
four bands retained for training. Each validation band contained 25 or 26
locations. Unlike the primary folds, the bands did not preserve 5 km
connected clusters or impose a minimum separation between training and
validation labels. These previously inspected folds were used in both the
fixed-model and nested-tuned scenario comparisons, not as an independent
test.

**Nested tuning and predictor-group comparison.**
Within each outer training set, four coordinate-based inner folds were used
to select among four pre-specified hyperparameter combinations per model by
mean inner-fold area under the receiver operating characteristic curve
(ROC-AUC). This was a limited grid search; Optuna was not used. RF
combinations varied minimum leaf size (2 or 4) and maximum features per split
(square root or 0.5 of the predictors). XGBoost combinations varied maximum
tree depth (2 or 3) and learning rate (0.05 or 0.1). Both models used 200
trees. Missing predictor values were median-imputed using the relevant
training split. Class imbalance was addressed using balanced RF class weights
and an XGBoost positive-class weight based on the training negative-to-
positive ratio; synthetic minority oversampling was not applied.

For each of the four negative-label strategies under both outer-fold
schemes, the nested procedure compared five predictor configurations:
geophysics (18 predictors); geochemistry (19); geophysics plus
geochemistry (37); geology/structure (8); and all three groups combined
(45). Parameters were selected separately for each classifier,
configuration, strategy and outer training fold. Each selected model was
then refitted on its corresponding outer training sample and scored on
the same held-out deposits and reviewed negative labels used for the other
configurations within that fold.

The original Scenario 1 spatial-fold predictor comparison and the
integrated comparisons for the other strategy–fold combinations were
retained; the integrated outer predictions in the latter combinations
were reconstructed and checked against the saved results. For Scenarios
2–4, the existing split-specific generated-negative selections were reused
unchanged across configurations: a given inner or outer split used the
same selected cells for every predictor group. Selection was performed
using all 45 predictors, including those omitted from reduced-configuration
models. Thus, these comparisons assess classifier inputs conditional on
the fixed selection procedure, not pipelines independent of the omitted
predictor groups. Scenario 1 used reviewed negatives rather than generated
cells. Outer-fold ROC-AUC and average precision were calculated for each
model and configuration. Means were calculated across folds without
weighting by fold size, and minimum and maximum fold ROC-AUC values were
retained to describe variability.
Average precision depends on the class proportions in each validation fold
and was not interpreted as regional positive predictive value.

### 3.4. Negative-label strategies, sensitivity and feature importance

#### 3.4.1. Alternative negative-label strategies

Four training-negative strategies were evaluated using the same 45
predictors and the same held-out deposits and reviewed negative labels
within each fold scheme. **Scenario 1** retained the reviewed
training drillholes and is the baseline used for the primary models and
final maps. Its basis is observed drillhole evidence, not a mathematical
distance criterion; the labels do not establish absence.

**Scenario 2** replaced the reviewed training negatives with grid cells
dissimilar to the training deposits in predictor space. This adapts the
cosine-based selection procedure of Parsa and Cumani (2025) to the
Bathurst predictors and grid. Within each fold, missing values were first
replaced using predictor medians fitted on eligible grid cells. For a
nonconstant predictor $k$, the imputed value $\tilde{x}_{ik}$ at cell or
deposit $i$ was then scaled as

$$
z_{ik} = \frac{\tilde{x}_{ik}-a_k}{b_k-a_k},
\tag{1}
$$

where $a_k$ and $b_k$ are the minimum and maximum of that imputed predictor
among eligible grid cells. For a constant eligible-grid predictor, the
scaler used a unit denominator. The same fitted transformation was
applied to the training deposits; their transformed values were not
clipped to the grid's range.

For eligible cell $i$, mean cosine similarity to the $m$ training deposits
was

$$
s_i = \frac{1}{m}\sum_{j=1}^{m}
\frac{\mathbf{z}_i^{\mathsf T}\mathbf{z}_j}
{\lVert\mathbf{z}_i\rVert_2\lVert\mathbf{z}_j\rVert_2}.
\tag{2}
$$

Here $\mathbf{z}_i$ and $\mathbf{z}_j$ are the scaled predictor vectors
for the cell and deposit, respectively. Cosine similarity compares
vector directions in predictor space, not geographic distance. Eligible
zero-vector cells were excluded because their similarity is undefined;
a zero-vector training deposit would make selection fail. Cells at or
below the 10th percentile of defined cell similarities were sampled
uniformly without replacement, including cutoff ties.

**Scenario 3** instead used Mahalanobis distance, which accounts for the
covariance structure of the deposit predictors (Mahalanobis, 1936). Only
complete eligible grid cells and complete training deposits were used for
distance selection. The complete grid cells supplied predictor means and
standard deviations for standardization; the same transformation was
applied to the complete deposits. Let $\mathbf{z}_j$ denote a standardized
complete deposit, $\boldsymbol{\mu}$ their mean, and $\mathbf{S}$ their
empirical covariance, calculated with divisor $n$ for $n$ complete
deposits. The regularized covariance was

$$
\widehat{\boldsymbol{\Sigma}} =
(1-\lambda)\mathbf{S}
+ \lambda\frac{\operatorname{tr}(\mathbf{S})}{p}\mathbf{I},
\qquad 0\leq\lambda\leq 1,
\tag{3}
$$

where $p=45$, $\mathbf{I}$ is the identity matrix and $\lambda$ is the
Ledoit–Wolf shrinkage coefficient estimated from the complete deposits
(Ledoit and Wolf, 2004). Shrinkage addresses covariance instability,
particularly relevant because fewer complete deposits than predictors
were available in each fold. The distance of a standardized eligible cell
$\mathbf{z}_i$ from the deposit centre was

$$
d_i =
\sqrt{(\mathbf{z}_i-\boldsymbol{\mu})^{\mathsf T}
\widehat{\boldsymbol{\Sigma}}^{-1}
(\mathbf{z}_i-\boldsymbol{\mu})}.
\tag{4}
$$

Cells at or above the 90th percentile of these distances were sampled
uniformly without replacement, including cutoff ties. Across folds, 25–41
training deposits were complete for distance estimation; all training
deposits, including incomplete ones, remained in classifier training.
Distance from the deposit distribution does not establish that a cell is
unmineralized.

**Scenario 4** combined the reviewed training negatives with the same
Mahalanobis-selected cells used in Scenario 3. Thus, for each fold and
selection repeat,

$$
N_4 = N_1 \cup N_3,
\qquad |N_3| = |N_1|,
\tag{5}
$$

where $N_1$ is the set of reviewed training negatives and $N_3$ the
generated Scenario 3 cells. The sets are disjoint because labelled cells
were excluded from generated candidates. This combination retains
drillhole evidence while adding predictor-space contrast; it also doubles
the number of training negatives.

#### 3.4.2. Negative-label removal sensitivity

The geological distribution of negative labels was summarized using the
100 m geology raster and distances to known VMS locations. Sensitivity to
negative-label selection was assessed by randomly removing 10% or 20% of
the available training negatives within each outer fold. Ten random
repetitions were conducted at each removal rate; validation labels were
unchanged. These experiments used fixed, untuned model settings and
training-only median imputation. For each repetition, ROC-AUC was averaged
across the five folds; ranges across these repeat-level means were used to
describe sensitivity to the random removals. The removal rates were
hypothetical and were not estimates of mislabelling.

#### 3.4.3. Fixed-model negative-label sensitivity experiments

For the primary spatial folds, generated candidates excluded all labelled
cells and cells within 5 km of any held-out label. Selection was performed
separately in each fold using only its training deposits. Scenarios 2 and 3
matched the 58–70 reviewed training negatives available per fold; Scenario 4
added an equal number of generated negatives to those reviewed negatives.
RF balanced class weights and the XGBoost positive-class weight reflected
the training class counts.
Classifier median imputation was fitted using training data for every
scenario, independently of Scenario 2's selection-stage imputation.
Ten selections were made for Scenarios 2–4 using fold- and repeat-specific
seeds derived from base seed 42; Scenario 1 was unchanged. ROC-AUC and
average precision were averaged across folds and
then across selections. For each selection, held-out deposits captured
within the nominal top 20% of each fold's whole-grid map were summed across
folds; ties at each cutoff were included. The reported capture and its
range summarize the ten selections, not a single combined map.
Full-survey interpolation and globally fitted geochemical transformations
remained shared across folds. These sensitivity models were not retuned and
did not replace the primary nested-tuned models or final maps.

The four strategies were also evaluated using the easting-quantile folds
defined in Section 3.3. Generated-negative candidates were excluded from
the entire held-out band, all labelled cells and the 5 km buffers around
held-out labels. Scenarios 2 and 3 matched the 61–75 reviewed training
negatives per band; Scenario 4 added an equal number of generated negatives.
Selection was repeated ten times for Scenarios 2–4 using the same fixed
model settings, score-based selection procedures and capture calculations
described above. The same held-out labels were used across all four
strategies within each band.

#### 3.4.4. Nested-tuned negative-label comparisons

The integrated scenario comparison evaluated all four strategies with the
same limited nested hyperparameter search under both the five primary spatial folds and the
five easting bands, using all 45 predictors in every case. The additional
five-configuration comparison for each scenario and fold scheme is described
in Section 3.3. Each outer training set used four
coordinate-derived, cluster-preserving inner folds to select parameters by
mean ROC-AUC.
Scenario 1 retained the reviewed training negatives. Scenario 2 replaced
them with a matched sample from the lowest cosine-similarity decile;
eligible-cell imputation and scaling followed the fixed-model selection
procedure. Scenario 3 replaced them with a matched sample of complete-case
cells from the highest Mahalanobis-distance decile. Scenario 4 retained the
reviewed negatives and added a matched sample of Mahalanobis-selected cells.
Selection used only the deposits in the relevant training split; for
Mahalanobis selection, standardization used complete eligible grid cells
and Ledoit–Wolf covariance was fitted to complete training deposits.

Generated candidates excluded all labelled cells and cells within 5 km of
held-out labels. Inner selections excluded both outer and inner validation
labels and their buffers; easting runs also excluded the entire outer
held-out band. Within corresponding splits, Scenarios 3 and 4 used the same
eligible candidates and selection seeds. One reproducible generated-negative
selection was made per inner or outer split and shared across model and
hyperparameter fits, unlike the ten selections in the fixed-model
sensitivity experiments. The same held-out deposits and reviewed negative
labels were used for all four strategies within each fold scheme. Unlike
the primary spatial folds, easting bands did not enforce a 5 km separation
between reviewed training and validation labels.

For each scenario, fold scheme and classifier, outer-fold ROC-AUC and
average precision were calculated on the held-out labels and averaged
without weighting by fold size. The minimum and maximum fold ROC-AUC values
were retained to describe variability.

For capture assessment, each outer-fold model also scored the complete
study grid. Whole-grid score quantiles defined nominal 10%, 20% and 30%
area cutoffs, including ties; capture counts were pooled across the five
disjoint held-out folds.

After outer-fold evaluation, each scenario was tuned using four
coordinate-derived inner folds defined from all 128 labelled locations and
refitted on its scenario-specific training sample for its full-study map.
Scenario 1 used 45 deposits and 83 reviewed negatives; Scenarios 2 and 3
each used the 45 deposits and 83 generated negatives; Scenario 4 used the
45 deposits, 83 reviewed negatives and 83 generated negatives. Scenarios 3
and 4 used the same reproducible full-data Mahalanobis selection. These
full-data maps are not the outer-fold models and do not provide independent
validation. Scenario 1's full-data RF and XGBoost maps are identical across
the spatial- and easting-assessment runs; neither set of held-out models is
the final map-producing fit. Scenario 1 selected the same final
hyperparameters and training sample as the primary models; Scenario 3
selected a different RF setting and used generated rather than reviewed
negatives.

#### 3.4.5. Permutation importance and SHAP analysis

For each integrated outer-fold model, permutation importance was calculated
on its held-out labelled locations as the decrease in ROC-AUC after
permuting each predictor ten times. Importance values were averaged over
permutations within each fold and then across folds. A negative decrease
indicates that permutation increased the fold ROC-AUC. The resulting values
describe model reliance on individual predictors under this procedure;
they do not establish causal geological relationships.

Interventional TreeSHAP was applied to the positive-class scores of the
fixed-model full-data RF and XGBoost fits for all four scenarios. Each
model's imputed training locations served as both the explanation sample
and background. Scenario 1 used 45 deposits and 83 reviewed negatives;
Scenarios 2 and 3 each used 45 deposits and 83 generated negatives;
Scenario 4 used 45 deposits, 83 reviewed negatives and 83 generated
negatives. The fixed fits used one reproducible full-data selection where
applicable, not the ten fold-specific selections. Each reconstructed fixed
model's scores were checked against its saved full-study map.

The same TreeSHAP procedure was applied separately to the nested-tuned
full-data RF and XGBoost fits for all four scenarios, using each model's
own imputed training locations as both explanation sample and background.
Their sample counts and negative-label composition followed the same
scenario definitions; the nested-tuned Scenario 1 fit and its 128 training
locations correspond to the primary final model.

Features were summarized by mean absolute SHAP value. Because fitted models,
training samples and backgrounds can differ, values and rankings must be
interpreted in their respective contexts. These explanations describe
fitted models on their training samples; they are not fold-specific,
independent validation, causal effects or study-grid-wide importance.

#### 3.4.6. Geochemical-availability sensitivity

A separate geochemical-availability sensitivity analysis assigned till
stations to the fold of their nearest labelled location. For each validation
fold, stations assigned to that region were withheld when rebuilding
geochemical interpolation and the associated zero replacement, scaling,
PCA and factor-analysis transformations. Models were then evaluated at the
held-out labelled locations using fixed, untuned settings and training-only
imputation. This experiment compared a full-survey scenario with a
reduced-station-availability scenario; it did not isolate interpolation
error alone.

### 3.5. Full-data mapping, capture assessment and target screening

**Fixed-model sensitivity maps.** Full-data RF and XGBoost score maps were
produced separately for all four strategies using the fixed settings of the
sensitivity experiments, not the tuned settings of the primary maps.
Scenario 1 used all 45 deposits and 83 reviewed drillholes; Scenario 2
replaced the drillholes with 83 cosine-selected cells; Scenario 3 replaced
them with 83 complete-case Mahalanobis-selected cells; and Scenario 4
combined the 83 reviewed drillholes with 83 Mahalanobis-selected cells.
Each generated-negative strategy used one reproducible full-data selection
(seed 42). For the Scenario 3 and 4 selection, covariance was estimated
from the 43 complete deposits, although all 45 deposits were used for
classifier training. The spatial and easting folds assessed the strategies
but did not define the pixels of the full-data maps.

For the separately exported Scenario 1 and 3 fixed-model maps, the top 10%,
20% and 30% of full-study cells were selected separately by each model's
score quantiles, including ties. Four-neighbour connected cells were
polygonized into individual-model target
layers, without area or distance filters. These include both model-only and
model-shared cells; they are not the shared-zone intersections used for the
primary shortlist. Scores are uncalibrated and not necessarily comparable
across models. All mapped deposits were training labels rather than an
independent evaluation set.

The same per-model quantile thresholds were also used to identify cells
ranked within both RF and XGBoost top 10%, 20% and 30% areas for each of
these two fixed-model scenarios. Shared cells were polygonized using
four-neighbour connectivity, including ties at each model's cutoff, with no
minimum-area or distance filter. These fixed-model scenario-specific shared
zones are separate from the primary tuned-model shortlist; their known-deposit
counts are apparent training intersections, not held-out capture.

**Nested-tuned scenario maps and capture.** For each strategy, RF and XGBoost
were tuned over the same limited grids using four coordinate-based,
cluster-preserving folds formed from all 128 labelled locations, then
refitted on the strategy's full-data training sample and applied separately
to the study grid. The primary final maps are the separate Scenario 1 RF
and XGBoost full-data fits, not the spatial or easting outer-fold models.
The Scenario 1 full-data maps are identical across the two assessment runs.
Individual-model
target GeoPackages were exported from these maps for all four strategies.
Each contains four-neighbour connected top-10%, top-20% and top-30% layers,
with score ties included and no area or distance filter. Top-10 TreeSHAP
summaries used each final model's training locations as the explanation and
background sample.

Apparent capture for the primary final maps was assessed by comparing
training locations with the highest-scoring 10%, 20% and 30% of each map.
For held-out capture, each nested-tuned outer-fold model was refitted on its
training data and scored across the complete study grid. The primary spatial
models used buffered training folds; easting models used the other four bands,
with generated negatives reselected for each outer fit as described above.
Each fold model's cutoff was calculated from its own full-grid score
distribution. Held-out deposit and negative-label counts were pooled across
the five disjoint labelled folds; the reported mapped-area fraction is the
average across five distinct fold maps, not an area measured on one combined
map. Cells tied at a cutoff were included. Sensitivity, specificity and
precision were calculated relative to the labelled sample.

For the primary target screen, cells selected by both Scenario 1 full-data
models at each nominal cutoff were grouped into zones using four-neighbour
connectivity. No outer-fold predictions were combined to construct these
zones. For the
shared top-10% zones, minimum-area thresholds of 0.5, 1 and 2 km² were
crossed with minimum distances of 0.5, 2 and 5 km from known VMS locations.
Thresholds were inclusive. Selected zones were characterized using mapped
geology and intersecting occurrence and till station records. The screens
were intended to organize geological review, not to establish new deposits.
All full-data map scores are relative and uncalibrated; maps, target polygons
and SHAP summaries are not independent validation.

## 4. Results

Results are presented for the core-element multivariate geochemical
analysis, spatial model performance, sensitivity experiments, prospectivity
patterns and key model predictors. The spatial assessment is distinguished
from the final maps fitted to all labelled locations; neither constitutes
independent validation.

### 4.1. Multivariate geochemical associations

The four principal components and four factors derived from the 11 core
elements are summarized in Table 2. PC1 has positive coefficients for As,
Cu, Sb and Zn and negative coefficients for Ni, Ba, Fe and Ag. PC2 has
positive coefficients for Fe and Ba and negative coefficients for Mo, Ni
and Ag. PC3 is most strongly associated with a positive Co coefficient,
whereas PC4 has a relatively large positive Pb coefficient and a negative
Cu coefficient.

Among the factor loadings, FA1 is characterized by a strong positive Ag
loading and a negative Mo loading; FA2 has a strong positive Mo loading and
negative Ba and Fe loadings. FA3 has a strong positive As loading and a
negative Ni loading, while FA4 has a negative Fe loading and a positive Co
loading. These patterns describe the fitted transformations and require
geological investigation before being attributed to particular processes.

**Table 2.** PCA component coefficients and factor-analysis loadings for
the 11 standardized centred log-ratio-transformed core elements.

| Element | PC1 | PC2 | PC3 | PC4 | FA1 | FA2 | FA3 | FA4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ag | -0.278 | -0.339 | -0.446 | -0.185 | 0.957 | 0.285 | 0.027 | 0.000 |
| As | 0.429 | 0.120 | -0.353 | -0.055 | -0.305 | 0.024 | 0.938 | -0.018 |
| Ba | -0.286 | 0.476 | -0.057 | -0.237 | 0.107 | -0.476 | -0.202 | -0.407 |
| Co | 0.066 | -0.019 | 0.676 | -0.293 | -0.213 | -0.237 | -0.289 | 0.502 |
| Cu | 0.396 | 0.020 | 0.094 | -0.427 | -0.330 | -0.058 | 0.394 | 0.368 |
| Fe | -0.282 | 0.477 | -0.051 | -0.059 | 0.022 | -0.423 | -0.273 | -0.573 |
| Mo | 0.267 | -0.373 | -0.018 | 0.298 | -0.549 | 0.832 | -0.024 | -0.004 |
| Ni | -0.286 | -0.361 | 0.380 | 0.003 | 0.095 | -0.118 | -0.478 | 0.170 |
| Pb | -0.036 | 0.292 | 0.214 | 0.687 | -0.167 | -0.304 | -0.180 | -0.010 |
| Sb | 0.388 | 0.157 | -0.011 | 0.207 | -0.382 | -0.093 | 0.404 | 0.200 |
| Zn | 0.334 | 0.190 | 0.120 | -0.174 | -0.318 | -0.138 | 0.236 | 0.264 |

PC columns contain component coefficients, not element–component
correlations; FA columns contain factor loadings. Values are rounded to
three decimal places. Signs are relative to the chosen component or factor
orientation and do not alone establish geological or causal relationships.

### 4.2. Model performance under spatial cross-validation

The Scenario 1 primary-spatial predictor-group comparison did not show an
improvement from combining geophysics and till geochemistry (Table 3).
Mean fold ROC-AUC for the combined geophysical–geochemical model was
0.541 for RF and 0.557 for
XGBoost, compared with 0.580 and 0.574, respectively, for geophysics alone.
The geology/structure configuration had the highest mean fold ROC-AUC for
both algorithms, although fold ranges were broad. Integrated models yielded
mean ROC-AUC values of 0.573 for RF and 0.595 for XGBoost.

**Table 3.** Scenario 1 mean outer-fold ROC-AUC and range across the five
primary spatial folds.

| Predictor group | RF | XGBoost |
|---|---:|---:|
| Geophysics | 0.580 (0.275–0.786) | 0.574 (0.341–0.714) |
| Geochemistry | 0.509 (0.176–0.769) | 0.493 (0.088–0.769) |
| Geophysics + geochemistry | 0.541 (0.165–0.769) | 0.557 (0.187–0.694) |
| Geology/structure | 0.727 (0.469–0.949) | 0.675 (0.444–1.000) |
| Integrated | 0.573 (0.110–0.744) | 0.595 (0.143–0.810) |

For the integrated models, mean fold average precision was 0.465 for RF
(range 0.241–0.720) and 0.494 for XGBoost (0.246–0.720). Both models
performed poorly in the fold containing seven deposits and 13 negative
labels, where ROC-AUC was 0.110 for RF and 0.143 for XGBoost. The two
folds with only three deposits also contributed to uncertainty in
fold-specific estimates.

The additional predictor-configuration comparison showed that the highest
mean fold ROC-AUC varied with negative-label strategy, fold scheme and
classifier (Table 3a). Under the primary spatial folds, Scenario 2's
highest means were 0.631 for geophysics with RF and 0.667 for geophysics
plus geochemistry with XGBoost. Geology/structure ranked highest for both
classifiers in Scenarios 3 and 4, although its Scenario 3 RF mean (0.588)
was close to the geophysics-only mean (0.584). Under easting folds, the
integrated configuration ranked highest for both Scenario 1 classifiers
(0.711 and 0.703), while geophysics plus geochemistry ranked highest for
both Scenario 2 classifiers (0.681 and 0.646). It exceeded geophysics alone
for both classifiers in all four easting comparisons, but not consistently
under the primary spatial folds.

Fold-level variation remained considerable. For example, Scenario 2
geophysics-only RF ROC-AUC ranged from 0.165 to 0.857 under the primary
folds. The configuration with the highest mean ROC-AUC did not always have
the highest mean average precision: for Scenario 3 RF under easting
folds, geophysics plus geochemistry had mean ROC-AUC 0.672 and average
precision 0.548, whereas geophysics alone had 0.652 and 0.592,
respectively. These descriptive differences do not establish superiority:
folds are small and previously inspected, and generated negatives for
Scenarios 2–4 were selected using all 45 predictors even when the classifier
used only a subset. Fold-level ROC-AUC and average precision are available
in the linked results.

**Table 3a.** Mean outer-fold ROC-AUC for additional strategy and fold
combinations. Each entry gives RF/XGBoost. Scenario 1 under primary spatial
folds is reported in Table 3. Means are unweighted across five folds.

| Fold scheme | Scenario | Geophysics | Geochemistry | Geophysics + geochemistry | Geology/structure | Integrated |
|---|---|---:|---:|---:|---:|---:|
| Primary spatial | 2 | 0.631/0.647 | 0.549/0.577 | 0.587/0.667 | 0.525/0.553 | 0.506/0.557 |
| Primary spatial | 3 | 0.584/0.539 | 0.528/0.511 | 0.570/0.572 | 0.588/0.638 | 0.571/0.551 |
| Primary spatial | 4 | 0.637/0.560 | 0.480/0.489 | 0.553/0.493 | 0.661/0.637 | 0.609/0.519 |
| Easting | 1 | 0.640/0.644 | 0.609/0.598 | 0.682/0.672 | 0.700/0.683 | 0.711/0.703 |
| Easting | 2 | 0.591/0.575 | 0.623/0.639 | 0.681/0.646 | 0.545/0.582 | 0.603/0.602 |
| Easting | 3 | 0.652/0.647 | 0.623/0.646 | 0.672/0.689 | 0.611/0.624 | 0.654/0.707 |
| Easting | 4 | 0.677/0.615 | 0.648/0.604 | 0.682/0.655 | 0.687/0.682 | 0.703/0.680 |

#### 4.2.1. Held-out and apparent deposit capture

At the nominal top-20% area cutoff, the spatially held-out RF models
captured 18 of 45 deposits and excluded 58 of 83 negative labels; the
corresponding XGBoost figures were 14 deposits and 55 negative labels
(Table 4). RF captured more held-out deposits at each of the three
area cutoffs, whereas XGBoost had a slightly higher mean fold ROC-AUC.
These summaries describe different aspects of ranking performance and do
not establish that one model will generalize better to unexplored ground.

**Table 4.** Pooled held-out capture at fold-specific whole-grid cutoffs.
Percentages in the last column describe only selected labelled locations.

| Model | Top area | Deposits captured | Negative labels excluded | Label-sample precision |
|---|---:|---:|---:|---:|
| RF | 10% | 9/45 (20.0%) | 69/83 (83.1%) | 39.1% |
| RF | 20% | 18/45 (40.0%) | 58/83 (69.9%) | 41.9% |
| RF | 30% | 24/45 (53.3%) | 47/83 (56.6%) | 40.0% |
| XGBoost | 10% | 5/45 (11.1%) | 73/83 (88.0%) | 33.3% |
| XGBoost | 20% | 14/45 (31.1%) | 55/83 (66.3%) | 33.3% |
| XGBoost | 30% | 21/45 (46.7%) | 50/83 (60.2%) | 38.9% |

By contrast, both final all-label models placed all 45 training deposits
within their top 10% of mapped cells. This is apparent training-set capture
and is not comparable to an independent discovery rate.

### 4.3. Model robustness and sensitivity

The following experiments use fixed, untuned models and address different
sources of sensitivity from the nested-tuned model comparison above.

#### 4.3.1. Negative-label distribution and removal sensitivity

At the negative-label locations, the rasterized geology was most commonly
Tetagouche Group (42/83; 50.6%), California Lake Group (14/83; 16.9%)
and Miramichi Group (9/83; 10.8%). At the positive locations, 24/45
(53.3%) were assigned to the Tetagouche Group and 12/45 (26.7%) to the
California Lake Group. The median distance from a negative-label location
to the nearest known deposit was 3.61 km, with a range of 1.07–17.92 km.

The negative-removal experiment produced model-dependent responses
(Table 5). RF mean ROC-AUC increased from 0.567 at baseline to 0.596 and
0.590 following 10% and 20% removal, respectively. The corresponding
XGBoost mean decreased from 0.563 to 0.556 and 0.540. The ranges across
random-removal repetitions overlap substantially and do not identify
incorrect labels.

**Table 5.** Fixed-model negative-removal sensitivity. Ranges are across
ten repeat-level five-fold means, not across individual folds.

| Removal | RF mean ROC-AUC (repeat range) | XGBoost mean ROC-AUC (repeat range) |
|---:|---:|---:|
| 0% | 0.567 (0.567–0.567) | 0.563 (0.563–0.563) |
| 10% | 0.596 (0.574–0.628) | 0.556 (0.478–0.632) |
| 20% | 0.590 (0.541–0.615) | 0.540 (0.459–0.582) |

#### 4.3.2. Negative-label selection sensitivity

The alternative negative strategies produced model- and metric-dependent
results (Table 6). Relative to the reviewed-negative baseline, the combined
Scenario 4 had higher mean RF ROC-AUC and held-out capture, but lower mean
XGBoost ROC-AUC despite higher capture. Repeat ranges describe variation in
generated selections, not confidence intervals. They do not establish that
one strategy is statistically superior.

**Table 6.** Fixed-model negative-label selection sensitivity. ROC-AUC and
average precision (AP) are means of five fold values, averaged over ten
selections for Scenarios 2–4. Ranges for ROC-AUC are minima and maxima of
the five-fold means across selections. Capture is the percentage of the
45 held-out deposits pooled across five separate fold-specific maps at
their nominal top 20%, averaged across selections; its range is across
selections. Scenario 1 is unchanged across repetitions. Cutoff ties are
included, so actual selected area can exceed 20%. These fixed-model
results are distinct from the nested-tuned primary assessment.

| Training-negative strategy | Model | Mean ROC-AUC (repeat range) | Mean AP | Mean capture % (repeat range) |
|---|---|---:|---:|---:|
| 1: reviewed drillholes | RF | 0.567 (0.567–0.567) | 0.441 | 40.0 (40.0–40.0) |
| 1: reviewed drillholes | XGBoost | 0.563 (0.563–0.563) | 0.434 | 33.3 (33.3–33.3) |
| 2: cosine dissimilarity | RF | 0.530 (0.489–0.574) | 0.473 | 41.3 (33.3–51.1) |
| 2: cosine dissimilarity | XGBoost | 0.548 (0.503–0.600) | 0.460 | 44.9 (31.1–55.6) |
| 3: Mahalanobis distance | RF | 0.555 (0.531–0.568) | 0.457 | 41.6 (33.3–51.1) |
| 3: Mahalanobis distance | XGBoost | 0.565 (0.540–0.604) | 0.461 | 45.6 (35.6–55.6) |
| 4: reviewed + Mahalanobis | RF | 0.590 (0.551–0.628) | 0.482 | 48.0 (44.4–53.3) |
| 4: reviewed + Mahalanobis | XGBoost | 0.542 (0.509–0.591) | 0.429 | 42.9 (35.6–48.9) |

At least one predictor was missing for 52 of 332 (15.7%) reviewed
training-negative instances across the five folds, compared with 2,356 of
3,320 (71.0%) generated training-cell instances across the ten Scenario 2
selections. These are counts of instances, not unique locations or
individual missing values. No generated Scenario 3 or 4 negative had a
missing predictor, but complete-case filtering excluded 112,538 of
389,333 study-grid cells (28.9%). Coverage differed among mapped units:
98.6% of Tetagouche cells were complete, compared with 14.9% of
Sheephouse Brook cells. Scenario 4's reviewed negatives and prediction
cells could still require imputation.

#### 4.3.3. Easting-quantile fold sensitivity

The five easting bands contained 25 or 26 validation locations each, but
their class counts remained uneven: from west to east, deposits and negative
labels numbered 4/22, 7/18, 18/8, 6/19 and 10/16. The closest training
and validation labels were approximately 428 m apart. Thus the bands provided
different geographic holdouts but did not preserve the primary folds' 5 km
label separation.

Under this partition, Scenario 1 had the highest mean ROC-AUC for both
models, whereas Scenario 3 had the highest mean held-out deposit capture
at the nominal top 20% (Table 7). Scenario 2's selected training cells had
at least one missing predictor in 2,231 of 3,320 instances (67.2%);
generated Scenario 3 and 4 negatives had none because of complete-case
selection. These instance counts do not represent unique cells.

**Table 7.** Fixed-model negative-label sensitivity using easting-quantile
folds. ROC-AUC and AP are unweighted five-fold means, averaged over ten
selections for Scenarios 2–4. ROC-AUC ranges are minima and maxima of
repeat-level five-fold means. Capture is the percentage of 45 held-out
deposits pooled across five separate fold-specific maps at each map's
nominal top 20%, averaged across selections; its range is across selections.
Scenario 1 is unchanged across repeats. Ties at area cutoffs are included.
These ranges describe selection variability, not confidence intervals.

| Training-negative strategy | Model | Mean ROC-AUC (repeat range) | Mean AP | Mean capture % (repeat range) |
|---|---|---:|---:|---:|
| 1: reviewed drillholes | RF | 0.735 (0.735–0.735) | 0.629 | 62.2 (62.2–62.2) |
| 1: reviewed drillholes | XGBoost | 0.704 (0.704–0.704) | 0.572 | 60.0 (60.0–60.0) |
| 2: cosine dissimilarity | RF | 0.619 (0.582–0.639) | 0.548 | 60.9 (55.6–64.4) |
| 2: cosine dissimilarity | XGBoost | 0.606 (0.566–0.652) | 0.494 | 55.8 (46.7–62.2) |
| 3: Mahalanobis distance | RF | 0.671 (0.635–0.694) | 0.527 | 70.7 (66.7–75.6) |
| 3: Mahalanobis distance | XGBoost | 0.659 (0.612–0.712) | 0.528 | 64.7 (55.6–73.3) |
| 4: reviewed + Mahalanobis | RF | 0.712 (0.696–0.729) | 0.601 | 68.9 (62.2–73.3) |
| 4: reviewed + Mahalanobis | XGBoost | 0.678 (0.647–0.719) | 0.553 | 61.1 (57.8–66.7) |

#### 4.3.4. Nested-tuned comparison of negative-label strategies

For the integrated 45-predictor models, all four strategies were evaluated
under both fold schemes (Table 8). Across the primary spatial folds, Scenario 4 had
the highest mean RF ROC-AUC (0.609), while Scenario 1 had the highest
mean XGBoost ROC-AUC (0.595). Under easting folds, Scenario 1 had the
highest mean RF ROC-AUC (0.711), while Scenario 3 had the highest mean
XGBoost ROC-AUC (0.707). Fold ranges overlapped substantially (Table 8).
These exploratory point estimates use one generated-negative selection per
split and do not establish statistical superiority. Easting-fold estimates
should not be interpreted as a controlled improvement over the primary
spatial results: the partitions differ and adjacent-band training labels
were not required to be 5 km from validation labels. Scenario 4 also uses
twice as many training negatives as Scenario 1 or 3, so its label composition,
sample size and class weighting change together.

On tuning each strategy using folds defined from all labelled locations and
refitting to its scenario-specific full-data training sample, Scenario 1 selected
the same RF and XGBoost settings as the primary model. As a result, its
full-data fitted models and SHAP rankings matched the primary case.
Scenario 3 selected RF `min_samples_leaf=4` and `max_features=0.5`;
XGBoost selected `max_depth=2` and `learning_rate=0.1`. Scenario 3's
full-data map and SHAP results therefore reflect both its alternative
negative sample and, for RF, a different selected setting.

**Table 8.** Nested-tuned outer-fold performance for all four negative-label
strategies under primary spatial and easting-quantile folds. Means are
unweighted across five folds; ranges are minimum–maximum fold ROC-AUC.
Scenario 1 spatial is the primary nested-tuned model.

| Evaluation case | Model | Mean ROC-AUC (range) | Mean average precision |
|---|---|---:|---:|
| Scenario 1 spatial folds (primary) | RF | 0.573 (0.110–0.744) | 0.465 |
| Scenario 1 spatial folds (primary) | XGBoost | 0.595 (0.143–0.810) | 0.494 |
| Scenario 2 spatial folds | RF | 0.506 (0.110–0.762) | 0.429 |
| Scenario 2 spatial folds | XGBoost | 0.557 (0.121–0.795) | 0.437 |
| Scenario 3 spatial folds | RF | 0.571 (0.044–0.949) | 0.515 |
| Scenario 3 spatial folds | XGBoost | 0.551 (0.099–0.846) | 0.456 |
| Scenario 4 spatial folds | RF | 0.609 (0.088–0.923) | 0.519 |
| Scenario 4 spatial folds | XGBoost | 0.519 (0.110–0.741) | 0.403 |
| Scenario 1 easting folds | RF | 0.711 (0.425–0.854) | 0.591 |
| Scenario 1 easting folds | XGBoost | 0.703 (0.388–0.833) | 0.637 |
| Scenario 2 easting folds | RF | 0.603 (0.406–0.736) | 0.469 |
| Scenario 2 easting folds | XGBoost | 0.602 (0.405–0.761) | 0.443 |
| Scenario 3 easting folds | RF | 0.654 (0.481–0.877) | 0.546 |
| Scenario 3 easting folds | XGBoost | 0.707 (0.516–0.912) | 0.592 |
| Scenario 4 easting folds | RF | 0.703 (0.381–0.956) | 0.615 |
| Scenario 4 easting folds | XGBoost | 0.680 (0.431–0.842) | 0.552 |

The fold-specific full-grid capture assessment pooled held-out deposits across
the five disjoint folds (Table 9). At the nominal top 20% area, capture
ranged from 31.1% to 40.0% for the primary spatial models, 53.3% to 60.0%
for Scenario 1 easting, and 66.7% to 71.1% for Scenario 3 easting. Under
the primary folds, Scenario 3 RF and Scenario 2 XGBoost each captured
23/45 deposits (51.1%) at this cutoff. Fold-to-fold ranges were wide, and
the easting results use a different partition without a 5 km
separation requirement for reviewed training labels; they should not be
interpreted as a controlled gain over the primary models. The primary
capture counts reproduce the previously reported assessment.

**Table 9.** Pooled held-out deposit capture at fold-specific whole-grid
area cutoffs. Entries show deposits captured out of 45, pooled capture
percentage, and the minimum–maximum fold capture percentage. Ties are
included; actual selected area can differ slightly from the nominal cutoff.

| Evaluation case | Model | Top 10% area | Top 20% area | Top 30% area |
|---|---|---:|---:|---:|
| Scenario 1 spatial folds (primary) | RF | 9/45 (20.0%; 0–33.3) | 18/45 (40.0%; 0–66.7) | 24/45 (53.3%; 0–100.0) |
| Scenario 1 spatial folds (primary) | XGBoost | 5/45 (11.1%; 0–33.3) | 14/45 (31.1%; 0–66.7) | 21/45 (46.7%; 14.3–66.7) |
| Scenario 2 spatial folds | RF | 10/45 (22.2%; 0–33.3) | 19/45 (42.2%; 14.3–50.0) | 28/45 (62.2%; 28.6–83.3) |
| Scenario 2 spatial folds | XGBoost | 11/45 (24.4%; 0–42.9) | 23/45 (51.1%; 14.3–66.7) | 31/45 (68.9%; 42.9–100.0) |
| Scenario 3 spatial folds | RF | 14/45 (31.1%; 0–100.0) | 23/45 (51.1%; 0–100.0) | 26/45 (57.8%; 0–100.0) |
| Scenario 3 spatial folds | XGBoost | 12/45 (26.7%; 0–66.7) | 20/45 (44.4%; 14.3–100.0) | 27/45 (60.0%; 14.3–100.0) |
| Scenario 4 spatial folds | RF | 17/45 (37.8%; 0–100.0) | 22/45 (48.9%; 0–100.0) | 26/45 (57.8%; 0–100.0) |
| Scenario 4 spatial folds | XGBoost | 13/45 (28.9%; 0–35.7) | 22/45 (48.9%; 14.3–66.7) | 25/45 (55.6%; 14.3–100.0) |
| Scenario 1 easting folds | RF | 20/45 (44.4%; 25.0–66.7) | 27/45 (60.0%; 40.0–83.3) | 30/45 (66.7%; 40.0–83.3) |
| Scenario 1 easting folds | XGBoost | 18/45 (40.0%; 20.0–50.0) | 24/45 (53.3%; 40.0–75.0) | 28/45 (62.2%; 50.0–75.0) |
| Scenario 2 easting folds | RF | 16/45 (35.6%; 0–50.0) | 27/45 (60.0%; 40.0–83.3) | 32/45 (71.1%; 50.0–83.3) |
| Scenario 2 easting folds | XGBoost | 14/45 (31.1%; 0–66.7) | 27/45 (60.0%; 42.9–83.3) | 32/45 (71.1%; 50.0–100.0) |
| Scenario 3 easting folds | RF | 21/45 (46.7%; 20.0–83.3) | 30/45 (66.7%; 30.0–100.0) | 34/45 (75.6%; 50.0–100.0) |
| Scenario 3 easting folds | XGBoost | 25/45 (55.6%; 30.0–100.0) | 32/45 (71.1%; 50.0–100.0) | 34/45 (75.6%; 50.0–100.0) |
| Scenario 4 easting folds | RF | 23/45 (51.1%; 10.0–83.3) | 28/45 (62.2%; 10.0–100.0) | 34/45 (75.6%; 40.0–100.0) |
| Scenario 4 easting folds | XGBoost | 15/45 (33.3%; 10.0–50.0) | 25/45 (55.6%; 30.0–83.3) | 35/45 (77.8%; 60.0–100.0) |

#### 4.3.5. Geochemical coverage and station-availability sensitivity

In the full-survey study grid, 223,663 of 389,333 cells (57.4%) lacked at
least one of the six sparse-element predictors in the 17-element raster
set. All 19 retained core-derived geochemical predictors were present in
every study cell. These figures describe coverage after interpolation, not
direct sampling at every cell; the sparse elements used a shorter search
radius than the core elements. This coverage comparison is descriptive and
is not, by itself, a performance test of sparse-element imputation.

Under the fixed-model full-survey scenario, integrated mean fold ROC-AUC
was 0.567 for RF and 0.563 for XGBoost. With validation-region stations
withheld, the means were 0.606 and 0.545, respectively. The corresponding
fold ranges were 0.110–0.769 and 0.286–0.857 for RF, and 0.143–0.738
and 0.286–0.714 for XGBoost. In the withheld scenario, 98 of 128 validation
locations had no geochemical predictors and required imputation. These
results therefore reflect a substantial change in data availability rather
than a controlled estimate of interpolation error.

### 4.4. VMS prospectivity patterns across the Bathurst Mining Camp

The intersection of the two full-data models' top-10% areas covered
257.14 km², or 6.60% of the study area, and comprised 1,282 four-neighbour
connected zones before filtering. The top-20% and top-30% intersections
covered 552.53 km² (14.19%) and 880.32 km² (22.61%), respectively.
All 45 training deposits fell within each shared area; this is an apparent
result because those deposits were used to fit both maps.

Applying the minimum-area and distance filters to the shared top-10% zones
yielded between zero and 30 zones per scenario (Table 10). The seven
nonempty scenarios contained 30 unique zones in total. Three of these
intersected mapped occurrence records, and 11 intersected one or more till
stations. The occurrence records provide context for geological follow-up,
but their deposit types and independence from the training data require
further verification. The number of intersecting stations describes direct
station locations, not the complete spatial support of interpolated
geochemical features.

For example, shared top-10% zone 92 covers 5.43 km² and is dominated by the
California Lake Group, whereas zone 484 covers 3.89 km² and is dominated
by Upper Silurian–Devonian mapped units. Zone 338 covers 3.13 km², is
dominated by the California Lake Group and intersects one occurrence
record and seven till stations. These are descriptive examples selected from
the scenario review, not a ranking of discovery probability or evidence that
the zones contain VMS deposits.

**Table 10.** Sensitivity of the shared top-10% shortlist to minimum zone
area and minimum distance from a known deposit.

| Minimum area (km²) | Minimum distance (km) | Number of zones | Combined area (km²) |
|---:|---:|---:|---:|
| 0.5 | 0.5 | 30 | 49.18 |
| 0.5 | 2 | 21 | 39.50 |
| 0.5 | 5 | 6 | 4.53 |
| 1 | 0.5 | 15 | 38.53 |
| 1 | 2 | 11 | 32.58 |
| 1 | 5 | 0 | 0.00 |
| 2 | 0.5 | 10 | 31.75 |
| 2 | 2 | 9 | 29.53 |
| 2 | 5 | 0 | 0.00 |

The four strategies' nested-tuned full-data maps yielded the individual-
model target zones in Table 11. For a given scenario and model, spatial and
easting analyses produced identical final maps because their full-data
refitting procedure was the same. Each model selected approximately 389.34,
778.67 and 1,168.00 km² at the nominal top-10%, top-20% and top-30%
thresholds. Polygon counts are unfiltered four-neighbour connected
components: counts can decrease as selected areas expand when adjacent
components merge. These are not discrete discoveries, and nested cutoff
layers are not independent.

**Table 11.** Numbers of individual-model target polygons from the nested-
tuned full-data maps. Unlike Table 10, these are not intersections of RF
and XGBoost or filtered shortlists. Full-data maps are identical across the
two outer-fold schemes for each strategy.

| Case | Model | Top 10% | Top 20% | Top 30% |
|---|---|---:|---:|---:|
| Scenario 1 (primary) | RF | 1,711 | 2,145 | 2,437 |
| Scenario 1 (primary) | XGBoost | 1,921 | 2,951 | 3,418 |
| Scenario 2 | RF | 975 | 995 | 857 |
| Scenario 2 | XGBoost | 1,558 | 1,708 | 1,292 |
| Scenario 3 | RF | 1,378 | 1,266 | 1,150 |
| Scenario 3 | XGBoost | 2,264 | 2,669 | 3,082 |
| Scenario 4 | RF | 1,765 | 2,502 | 3,145 |
| Scenario 4 | XGBoost | 1,863 | 2,999 | 3,620 |

The separately generated fixed-model shared RF–XGBoost zones are summarized
in Table 12. At the nominal top-10% cutoff, those shared areas were
267.32 km² for Scenario 1 and 279.19 km² for Scenario 3. They contained 45
and 39 known training deposits, respectively. These intersections are
apparent training-set results from the fixed-model sensitivity maps, not
the nested-tuned cases in Table 11 and not estimates of held-out capture.
The unfiltered polygon counts do not represent numbers of discoveries.

**Table 12.** Shared zones from the separate fixed-model Scenario 1 and 3 full-data
maps. The cutoff is applied separately to each model; threshold ties are
included. Each row describes four-neighbour shared polygons without area
or distance filtering. Percentages are relative to the whole study area.

| Scenario | Top area per model | Shared polygons | Shared area (km²) | Study area (%) | Known training deposits in shared cells |
|---|---:|---:|---:|---:|---:|
| 1: reviewed drillholes | 10% | 1,207 | 267.32 | 6.87 | 45 |
| 1: reviewed drillholes | 20% | 2,222 | 581.19 | 14.93 | 45 |
| 1: reviewed drillholes | 30% | 2,598 | 898.43 | 23.08 | 45 |
| 3: Mahalanobis distance | 10% | 1,503 | 279.19 | 7.17 | 39 |
| 3: Mahalanobis distance | 20% | 1,967 | 604.56 | 15.53 | 45 |
| 3: Mahalanobis distance | 30% | 2,131 | 954.63 | 24.52 | 45 |

### 4.5. Key predictors of VMS prospectivity

For RF, the largest mean decrease in held-out fold ROC-AUC was associated
with the first vertical derivative of magnetics (`mag_fvd`; 0.055), followed
by the gravity-derived `gra_txz_bmc` predictor (0.040) and the first
geochemical principal component (`geochem_pca_pc1`; 0.020). For XGBoost,
the largest mean decreases were associated with `gra_txz_bmc` (0.065),
`geochem_pca_pc1` (0.057) and fault density within 2 km (0.054).
`gra_txz_bmc` and `geochem_pca_pc1` had positive fold-mean importance in
all five folds for both models. Nevertheless, importance varied by fold:
for example, the RF `mag_fvd` decrease ranged from −0.010 to 0.140, and
the XGBoost `gra_txz_bmc` decrease ranged from 0.001 to 0.146.

**Table 13.** Top 10 predictors for each model ranked by mean held-out
permutation importance, expressed as the decrease in ROC-AUC averaged over
the five spatial folds.

| Rank | RF predictor | Mean ROC-AUC decrease | XGBoost predictor | Mean ROC-AUC decrease |
|---:|---|---:|---|---:|
| 1 | `mag_fvd` | 0.0547 | `gra_txz_bmc` | 0.0646 |
| 2 | `gra_txz_bmc` | 0.0402 | `geochem_pca_pc1` | 0.0565 |
| 3 | `geochem_pca_pc1` | 0.0199 | `fault_density_2km` | 0.0545 |
| 4 | `fault_density_2km` | 0.0176 | `gra_rtz_bmc` | 0.0496 |
| 5 | `dist_faults_m` | 0.0169 | `mag_rmi_bmc` | 0.0352 |
| 6 | `gra_rtz_bmc` | 0.0159 | `geochem_mo_ppm_log10_idw` | 0.0309 |
| 7 | `geochem_pb_ppm_log10_idw` | 0.0158 | `mag_fvd` | 0.0288 |
| 8 | `rad_u_bmc` | 0.0141 | `geochem_fa_factor3` | 0.0281 |
| 9 | `mag_thg` | 0.0133 | `rad_u_bmc` | 0.0246 |
| 10 | `geochem_ag_ppm_log10_idw` | 0.0115 | `geochem_ag_ppm_log10_idw` | 0.0225 |

Table 13 shows that both algorithms relied on magnetic and gravity
predictors, the first geochemical principal component and fault density
in at least some held-out folds. For example, permuting `mag_fvd`
decreased RF ROC-AUC by 0.0547 on average, while permuting `gra_txz_bmc`
decreased XGBoost ROC-AUC by 0.0646. These decreases indicate reliance on
the variables for ranking the held-out labels, not that the variables
directly represent mineralization. The presence of individual geochemical
and radiometric predictors among the top 10 likewise identifies patterns
for geological review rather than diagnostic signatures. Because fold
importance varied and correlated predictors can share importance, the
rankings should not be treated as a definitive ordering of geological
controls.

In the separate final-model SHAP analysis, the largest mean absolute
contributions at the training locations were `mag_fvd` (0.0392), nickel
(0.0369) and `gra_txz_bmc` (0.0358) for RF, and `geochem_pca_pc1`
(0.0532), nickel (0.0513) and `geochem_fa_factor3` (0.0486) for XGBoost.
These rankings describe the final models on the labelled sample and should
not be interpreted as held-out predictive importance or causal effects.

**Table 14. Scenario 1 — reviewed drillholes.** Top 10 predictors by mean
absolute SHAP value for the primary nested-tuned full-data fits, using
45 deposits and 83 reviewed negative locations as the explanation sample
and background.

| Rank | RF predictor | Mean absolute SHAP | XGBoost predictor | Mean absolute SHAP |
|---:|---|---:|---|---:|
| 1 | `mag_fvd` | 0.0392 | `geochem_pca_pc1` | 0.0532 |
| 2 | `geochem_ni_ppm_log10_idw` | 0.0369 | `geochem_ni_ppm_log10_idw` | 0.0513 |
| 3 | `gra_txz_bmc` | 0.0358 | `geochem_fa_factor3` | 0.0486 |
| 4 | `geochem_pca_pc1` | 0.0255 | `fault_density_2km` | 0.0452 |
| 5 | `geochem_mo_ppm_log10_idw` | 0.0242 | `gra_rtz_bmc` | 0.0409 |
| 6 | `geochem_fa_factor2` | 0.0228 | `mag_rmi_bmc` | 0.0380 |
| 7 | `mag_tdr_radians` | 0.0211 | `geochem_zn_ppm_log10_idw` | 0.0362 |
| 8 | `mag_rmi_bmc` | 0.0178 | `mag_tdr_radians` | 0.0353 |
| 9 | `geochem_pca_pc4` | 0.0158 | `gra_txz_bmc` | 0.0353 |
| 10 | `mag_thg` | 0.0139 | `geochem_mo_ppm_log10_idw` | 0.0306 |

Permutation importance and SHAP values measure different quantities on
different samples; their numerical values are not directly comparable.
Rankings are based on unrounded values, so values displayed at the same
precision may appear tied.

Table 14 describes how strongly predictors contributed to the final
models' scores at the labelled locations, on average, relative to the
training-sample background. Magnetic predictors occur prominently in the
RF ranking, whereas XGBoost assigns substantial contributions to
multivariate geochemical predictors, nickel and fault density. A high
mean absolute SHAP value does not indicate whether higher predictor values
increase or decrease scores; it summarizes contribution magnitude.

The two rankings need not agree. For example, nickel ranked second by
SHAP for both final models, but did not appear in either model's top 10
held-out permutation ranking; its mean RF permutation importance was
negative (−0.0283). This indicates that the final RF model used nickel
at the training locations even though permuting it improved held-out
ROC-AUC on average across the folds. Differences in models, samples,
feature correlations and the quantities measured may contribute to this
contrast; it does not by itself establish why nickel was influential or
whether it is a reliable exploration indicator.

The Scenario 1 full-data models produced the same predictions and SHAP
rankings in the spatial and easting assessment runs. For Scenario 2, the
VMS host-group indicator ranked first for RF and XGBoost, with mean
absolute SHAP values of 0.1090 and 0.2026 (Table 15).

**Table 15. Scenario 2 — cosine dissimilarity.** Top 10 predictors by mean
absolute SHAP value for the nested-tuned full-data fits, using 45 deposits and 83
cosine-selected negative cells as the explanation sample and background.

| Rank | RF predictor | Mean absolute SHAP | XGBoost predictor | Mean absolute SHAP |
|---:|---|---:|---|---:|
| 1 | `geol_is_vms_host_group` | 0.1090 | `geol_is_vms_host_group` | 0.2026 |
| 2 | `geol_is_cover_or_intrusive` | 0.0727 | `geochem_zn_ppm_log10_idw` | 0.0923 |
| 3 | `geochem_zn_ppm_log10_idw` | 0.0568 | `gra_rtz_bmc_analytical_signal` | 0.0353 |
| 4 | `dist_vms_host_contact_m` | 0.0501 | `gra_tzz_bmc` | 0.0314 |
| 5 | `geochem_sb_ppm_log10_idw` | 0.0455 | `geochem_sb_ppm_log10_idw` | 0.0169 |
| 6 | `geochem_mo_ppm_log10_idw` | 0.0137 | `geochem_pca_pc4` | 0.0166 |
| 7 | `gra_tzz_bmc` | 0.0134 | `mag_thg` | 0.0161 |
| 8 | `gra_rtz_bmc_analytical_signal` | 0.0129 | `rad_k_bmc` | 0.0138 |
| 9 | `gra_rtz_bmc_tdr_radians` | 0.0097 | `geochem_pca_pc3` | 0.0124 |
| 10 | `geochem_as_ppm_log10_idw` | 0.0092 | `gra_tyz_bmc` | 0.0113 |

For Scenario 3, interpolated zinc ranked first for both models, with mean
absolute SHAP values of 0.1312 for RF and 0.1033 for XGBoost (Table 16).

**Table 16. Scenario 3 — Mahalanobis distance.** Top 10 predictors by mean
absolute SHAP value for the nested-tuned full-data fits, using 45 deposits and 83
generated-negative cells as the explanation sample and background.

| Rank | RF predictor | Mean absolute SHAP | XGBoost predictor | Mean absolute SHAP |
|---:|---|---:|---|---:|
| 1 | `geochem_zn_ppm_log10_idw` | 0.1312 | `geochem_zn_ppm_log10_idw` | 0.1033 |
| 2 | `rad_th_bmc` | 0.0595 | `rad_th_bmc` | 0.0421 |
| 3 | `rad_thk_bmc` | 0.0372 | `rad_uk_bmc` | 0.0388 |
| 4 | `gra_rtz_bmc_analytical_signal` | 0.0262 | `gra_rtz_bmc_analytical_signal` | 0.0361 |
| 5 | `geol_is_vms_host_group` | 0.0227 | `geochem_pca_pc1` | 0.0349 |
| 6 | `gra_tzz_bmc` | 0.0168 | `geol_is_vms_host_group` | 0.0343 |
| 7 | `mag_tdr_radians` | 0.0144 | `mag_tdr_radians` | 0.0322 |
| 8 | `geochem_pca_pc1` | 0.0133 | `mag_fvd` | 0.0294 |
| 9 | `rad_uk_bmc` | 0.0128 | `geochem_ni_ppm_log10_idw` | 0.0276 |
| 10 | `geochem_sb_ppm_log10_idw` | 0.0125 | `gra_txz_bmc` | 0.0260 |

For Scenario 4, interpolated zinc ranked first for both models, with mean
absolute SHAP values of 0.0271 for RF and 0.0603 for XGBoost (Table 17).

**Table 17. Scenario 4 — reviewed drillholes plus Mahalanobis negatives.**
Top 10 predictors by mean absolute SHAP value for the nested-tuned
full-data fits, using 45 deposits, 83 reviewed
negative locations and 83 generated-negative cells as the explanation
sample and background.

| Rank | RF predictor | Mean absolute SHAP | XGBoost predictor | Mean absolute SHAP |
|---:|---|---:|---|---:|
| 1 | `geochem_zn_ppm_log10_idw` | 0.0271 | `geochem_zn_ppm_log10_idw` | 0.0603 |
| 2 | `mag_fvd` | 0.0235 | `mag_tdr_radians` | 0.0457 |
| 3 | `geochem_ni_ppm_log10_idw` | 0.0216 | `geochem_fa_factor2` | 0.0348 |
| 4 | `geochem_pca_pc1` | 0.0210 | `geochem_ni_ppm_log10_idw` | 0.0334 |
| 5 | `mag_tdr_radians` | 0.0194 | `geochem_pca_pc1` | 0.0331 |
| 6 | `mag_rmi_bmc` | 0.0163 | `rad_th_bmc` | 0.0321 |
| 7 | `geochem_fa_factor2` | 0.0151 | `mag_rmi_bmc` | 0.0294 |
| 8 | `gra_txz_bmc` | 0.0144 | `gra_txz_bmc` | 0.0282 |
| 9 | `geochem_mo_ppm_log10_idw` | 0.0139 | `fault_density_2km` | 0.0262 |
| 10 | `rad_th_bmc` | 0.0107 | `rad_uk_bmc` | 0.0198 |

These results describe contributions at each model's training locations
relative to its scenario-specific background. They are not held-out
importance or causal effects. Because fitted models, explanation samples
and backgrounds differ, SHAP magnitudes should not be interpreted as
directly comparable measures of geological importance across strategies.

For the separate fixed-model fits, the leading RF and XGBoost predictors,
respectively, were magnetic first vertical derivative and geochemical PC1
for Scenario 1; the VMS host-group indicator for both models in Scenario 2;
and interpolated zinc for both models in Scenarios 3 and 4. In Scenario 2
the mean absolute SHAP values for the leading indicator were 0.0683 and
0.2242; in Scenario 4 the leading zinc values were 0.0271 and 0.0532.
These are full-data, training-sample explanations with scenario-specific
backgrounds, not held-out or causal measures of geological importance.

## 5. Discussion

### 5.1. Controls on VMS prospectivity in the Bathurst Mining Camp

The controls considered here are variables and geological patterns
associated with the fitted model predictions; they should not be
interpreted as independently established causes of VMS mineralization.

The contribution of this study lies in its camp-scale assessment of
available geoscience data, its examination of negative-label sensitivity
and its transparent target-screening workflow. It extends the exploration
questions addressed by earlier work, including Parsa et al. (2023), without
claiming a new ML algorithm, the first regional integration, or superior
performance under directly comparable conditions. Clear documentation of
data sources, processing and model settings is needed to support
reproducibility and subsequent evaluation.

Considered together, the spatial assessment, sensitivity experiments and
target screens provide complementary evidence rather than successive
confirmations of the same prediction. Primary spatial-fold results describe
performance on held-out labels under the full-survey scenario. The
negative-removal, fixed-model selection-strategy and station-withholding
experiments assess sensitivity under untuned settings. Separately, the
nesting analysis tunes all four strategies within each outer training set
and evaluates them against held-out labels under both fold schemes. The
primary and scenario full-data maps are refitted models, not
the outer-fold models. None of these analyses provides an independently
verified exploration outcome.

The results support the use of regional data integration as a framework for
organizing camp-scale exploration, but they do not demonstrate that adding
till geochemistry consistently improved prediction over geophysics alone.
In Scenario 1 under the primary spatial folds, the geophysical–geochemical
configuration had a lower mean ROC-AUC than geophysics alone for both
algorithms; across the additional comparisons, results depended on the
strategy, fold scheme and classifier. The positive differences in all four
easting comparisons cannot be attributed to geochemistry alone or treated
as evidence of improved geographic transfer, because the partition and its
training–validation separation differ from the primary folds. Potential
explanations include sampling and interpolation effects, correlated
predictors, limited label coverage, or geological differences among folds;
the present analyses do not distinguish among these possibilities.

Geology/structure had the highest mean ROC-AUC in the Scenario 1
primary-spatial predictor-group comparison, but not in every scenario and
fold scheme. This suggests that the selected mapped geological and
structural variables were useful to these particular models under the
examined folds, but it does not establish a general geological ranking or
prove that geology-only modelling is optimal elsewhere. In Scenarios 2–4,
the comparison is conditional on proxy-negative selection using all 45
predictors; consequently, it does not isolate a predictor group's
contribution to the complete selection-and-classification pipeline. A
reduced-input classifier can still reflect omitted predictors through the
choice of training negatives. Each generated-negative scenario used only
one selection per split in this nested comparison, so the results also do
not quantify sensitivity to alternative selections. Differences in
ROC-AUC and average-precision rankings emphasize that the conclusions
depend on the evaluation metric as well as fold class proportions. Broad
fold ranges, limited tuning and repeated examination of the same folds
constrain comparisons. The very low integrated scores in one fold indicate
that performance was geographically uneven under this partition.

The full-survey geochemical workflow also affects interpretation. Although
the primary validation models did not train on labels in their validation
fold, interpolation and CLR-PCA/FA used survey information from across the
study area. The primary results therefore address a full-survey-available
setting, not a fully fold-isolated test of geochemical feature
construction. Withholding regional stations changed the available
information substantially: 98/128 validation locations then lacked all
geochemical predictors. The differing RF and XGBoost responses do not
isolate interpolation uncertainty or establish that withholding stations
improves transferability.

#### 5.1.1. Interpretation of predictor importance

The permutation analysis indicates that magnetic and gravity predictors,
the first core-geochemical principal component, and structural variables
contributed to predictions in at least some held-out folds. Positive
fold-mean importance for `gra_txz_bmc` and `geochem_pca_pc1` in both models
is a useful starting point for further geological investigation. However,
permutation importance measures model reliance rather than causation.
Correlated raw and derived variables can share or mask importance, and
permuting a single feature can produce unrealistic predictor combinations.
The first principal component is a multielement compositional summary.
Its coefficients identify a contrast among core elements, but its model
importance cannot be attributed to an individual element or geological
process without additional evidence.

The PC1 coefficients contrast positive weights for As, Cu, Sb and Zn with
negative weights for Ni, Ba, Fe and Ag in the standardized log-ratio data.
FA3, which was also prominent in final-model XGBoost SHAP results, has a
strong positive As loading and a negative Ni loading. These multielement
patterns may be useful for developing geological hypotheses, but the
present analysis does not separate possible effects of lithology, glacial
transport, sampling or mineralization. Likewise, the importance of magnetic,
gravity and structural predictors does not identify a unique source for
their geophysical responses.

In the nested-tuned easting comparison, the Scenario 3 full-data SHAP
rankings place interpolated zinc first for both algorithms, while Scenario
1 reproduces the primary rankings. This provides a hypothesis for examining
how generated-negative selection relates to geochemical model behaviour,
not evidence that zinc is a uniquely causal indicator. The Scenario 3
models were fitted to generated negatives and explained on a
scenario-specific training sample and background; consequently, rankings
do not isolate the effect of negative-label selection alone. Scenario 3's
full-data map uses one generated-negative sample, and correlated predictors
can redistribute contributions.

### 5.2. Implications for camp-scale exploration targeting

The final maps and shared-zone tables are useful for narrowing areas for
expert review, but agreement between models is not equivalent to
independent corroboration. Both algorithms used the same labels and largely
the same predictors, and the geology used to describe zones was also
available to the models. The top-10%, top-20% and top-30% screens are nested,
so apparent persistence across these cutoffs is not independent
replication. Occurrence records intersecting the three reviewed zones may
help guide follow-up, but they have already been inspected and their
occurrence types and independence remain to be verified. Their spatial
association with targets is therefore not treated as independent validation
or confirmation of concealed VMS mineralization. The absence of a recorded
occurrence does not establish that a zone is barren.

The four strategies' nested-tuned maps and individual-model target layers
allow comparison of final full-data fits under different negative-label
designs, not independent evidence that a target is mineralized. The
generated-negative maps each use one selection, and all four strategies use
the 45 known deposits for fitting. Scenario 1's final models and maps match
the primary because
its final training data and selected settings are identical. Differences in
Scenario 3 raw scores do not directly quantify changes in deposit
probability or model skill. The individual-model polygons are unfiltered
and include model-only cells. The separate fixed-model shared polygons in
Table 12 are not the nested-tuned target layers or the filtered shared
shortlist derived from the primary models. Their areas and polygon counts
describe those particular fits and thresholds, not demonstrated improvement
in exploration performance.

The contrast between apparent and held-out capture is important. Both
full-data maps placed all training deposits in their top 10%, while the
fold-specific held-out assessment captured 9/45 deposits for RF and 5/45
for XGBoost at the same nominal fraction. The former is a resubstitution
result; the latter is a spatial cross-validation summary based on five
different model maps and previously inspected folds. Neither is an
independently validated discovery rate. Label-sample precision is further
limited by negative-label uncertainty and the nonrepresentative sampled
class ratio.

The shortlist thresholds illustrate operational trade-offs rather than an
objectively optimal cutoff. Increasing minimum distance from known deposits
can direct attention farther from established sites, but it can also
exclude areas near known mineralization. Minimum area affects the number
and scale of polygons available for follow-up. Zones should therefore be
reviewed with independent geological evidence, data quality, access,
exploration history and practical constraints before being ranked for work.

For example, the shared top-10% screen contains 30 zones with a minimum
area of 0.5 km² and a minimum distance of 0.5 km. At the same minimum area,
requiring a 5 km distance leaves six zones; combining a 5 km distance with a
minimum area of 1 km² leaves none. These differences reflect the screening
rules, not a measured change in model skill or discovery probability.

### 5.3. Limitations and future directions

#### 5.3.1. Study limitations and negative-label sensitivity

Negative labels provide practical contrast where verified absence labels
are unavailable, but drillhole evidence is incomplete in space and depth.
Their geological and distance distributions describe the sampled labels
and should not be read as proof that any district is barren. Differences
between the negative-label and deposit samples may also reflect exploration
history and sampling rather than mineralization alone.

The removal experiment shows that changing the training-negative subset can
change the results, with different average responses for RF and XGBoost.
Because removals were random and hypothetical, the experiment does not
identify erroneous drillholes, estimate an error rate, or compare
alternative negative-label generation strategies by itself. The separate
fixed-model strategy comparison addresses selection sensitivity. Nested
tuning was additionally carried out for all four strategies under both
primary and easting outer folds, but only over the limited search grid.

Using reviewed drillholes for the primary models is a defensible,
evidence-based choice: each negative has drillhole evidence, whereas
dissimilar grid cells are assigned negative labels without demonstrating
absence of VMS mineralization. This choice is not proof that Scenario 1 is
the most accurate strategy or that every reviewed location is barren.
Under the original folds, Scenario 4 improved mean RF ROC-AUC and capture
relative to Scenario 1, but XGBoost ROC-AUC decreased while its capture
increased. Repeat ranges describe selection variability, not uncertainty
over independent samples, and results depend on a small, previously
inspected set of folds.
These comparisons neither establish statistical superiority nor confirm
that a dissimilarity strategy generalizes to other deposits or settings.

Selection and missing-data treatment also affect interpretation. Scenario 2
used imputed values for many selected cell instances, whereas the
complete-case Mahalanobis approach excludes a substantial and geologically
uneven part of the grid. Scenarios 2 and 3 differ in both distance metric
and missing-data handling, so their effects cannot be separated. Scenario 4
also doubles the number of training negatives relative to Scenarios 1 and
3 and changes class weights; changes in sample size, weighting and label
composition cannot be disentangled. Generated negatives may reflect
predictor coverage and exploration history as well as geology.

The fixed-model easting-quantile sensitivity experiment further illustrates
dependence on evaluation design. Scenario 1 had the highest mean ROC-AUC,
whereas Scenario 3 had the highest mean top-20% capture for both models.
Neither result establishes a generally superior strategy: these metrics
address different aspects of ranking, and repeat ranges reflect
generated-negative selection rather than sampling uncertainty. Differences
from the primary partition cannot be attributed to fold geometry alone
because validation membership and class proportions changed, the 5 km
separation of labelled training and validation locations was not enforced,
and the region eligible for generated negatives changed. Nearby labels can
share spatial information; the closer separation may influence performance,
but the experiment does not isolate or quantify that effect.

The additional nested-tuned easting analysis yielded mean ROC-AUC values of
0.711/0.703 for Scenario 1 RF/XGBoost and 0.654/0.707 for Scenario 3,
compared with 0.573/0.595 for the primary spatial folds. These are
descriptive estimates under different geographic holdouts, not evidence
that the easting design or either negative strategy improves generalization.
Easting validation bands do not preserve 5 km clusters or require that
reviewed training labels be 5 km from validation labels, allowing nearby
training and validation locations. Scenario 3 negative selection used
training deposits and excluded the held-out band and its buffer, but this
does not remove all spatial dependence in predictors or labels. Scenario 1's
full-data model matched the primary model, so differences in outer-fold
estimates arise from the easting evaluation and fold-specific training,
not a different final map.

The pooled top-20% held-out capture was 40.0% for primary RF and 31.1% for
primary XGBoost, compared with 60.0% and 53.3% for Scenario 1 and 66.7% and
71.1% for Scenario 3. Capture is a thresholded ranking measure, and its
fold ranges were broad (Table 9). The larger easting-fold capture values
should therefore be interpreted alongside the differing validation bands,
label composition and training-to-validation separation, not as evidence
that either negative-label strategy is superior. They are internal
fold-specific estimates rather than independent discovery rates.

The expanded nested comparison supports presenting Scenarios 1 and 3 as
contrasting interpretations, rather than as the two best strategies.
Scenario 1 retains direct drillhole evidence, whereas Scenario 3 examines
complete-case predictor-space contrast using generated rather than reviewed
training negatives. Reviewed negatives still set its sample size and serve
as validation labels. Neither source proves absence of mineralization. Scenario 4's
primary-fold RF mean ROC-AUC was higher than either of those scenarios,
although its XGBoost mean was lower and its training-negative count and class
weights also changed. The single-selection results and wide fold ranges
cannot establish a general winner. Maps for Scenarios 2 and 4 are therefore
retained as additional exploratory outputs rather than dismissed on the
basis of this comparison.

The labelled sample is small and may reflect historical exploration
priorities rather than the distribution of mineralization or unmineralized
ground across the camp. Two spatial folds contain only three deposits each,
making fold-specific metrics particularly sensitive to individual
locations. Two negative-label records occupy the same 100 m raster cell,
although they remain in the same fold under both partitions; they are not
independent predictor locations, but do not cause cross-fold cell overlap.
The negative-label drillholes provide incomplete evidence in
space and depth, and the sampled class proportions do not represent
regional deposit prevalence. Consequently, label-sample precision and
specificity should not be interpreted as regional discovery rates or as
definitive measures of barren ground.

The five primary folds and subsequent scenario comparisons were inspected
during development and do not provide an untouched test. In the implemented
fold comparisons, classifier fitting and median imputation used training
records, and the positive reference for generated-negative selection used
training deposits. For generated-negative selection, candidate exclusion
used the locations of all labelled records, including held-out locations, to
avoid labelled cells and enforce validation-point buffers or easting-band
exclusion. This is test-location-informed design, not direct use of
held-out class labels, but it does not represent a setting in which future
test locations are unknown. Scenario 1 easting models retained reviewed
training labels in the other bands and did not impose a 5 km label buffer.

Full-survey interpolation and globally fitted geochemical transformations
were shared across both fold schemes. At least one station contributed to
the interpolation of the same core-element predictor at a validation cell
and a training-label cell for 12 of 128 validation locations under the
original folds and 64 of 128 under the easting folds. This audit considered
up to 12 nearest valid stations within 5 km of each labelled raster-cell
centre. Shared station inputs and transformations constitute transductive
predictor use, not by themselves direct leakage of held-out class labels.
Their suitability depends on the full survey being available at prediction
time; the cross-validation results do not evaluate a setting without that
coverage. Spatial dependence, especially under the closer easting
partition, can also affect performance without establishing label leakage.
Neither the magnitude nor the direction of any resulting bias is known.

The alternative withheld-region experiment changed station availability
enough that 98 of 128 validation locations lacked all geochemical
predictors; it therefore does not isolate the effect of information
sharing alone. Full-map capture thresholds also use the distribution of
scores across the study grid, including validation locations, and describe
whole-map ranking rather than thresholds chosen independently of the
prediction area. Final maps were fitted using known labels, and target
attributes refer to known deposits; neither provides independent
validation. Interpolation, detection-limit treatment,
raster resolution, mapped geology and possible information embedded in
source datasets introduce additional uncertainty not fully quantified by
the present models. The 100 m grid does not itself resolve mineralization
geometry or depth.

Hyperparameter tuning was restricted to four combinations per algorithm;
the models should therefore be considered preliminary limited-search
models, not fully optimized models. The search does not establish optimal
model settings or demonstrate that further tuning is unnecessary. The
negative-removal, fixed-model selection-strategy and withheld-region
analyses used untuned settings. Nested tuning was performed for Scenario 1
and Scenario 3 under easting outer folds, but not separately for Scenarios 2
and 4 or the withheld-region scenario. The final model scores are not
calibrated probabilities, and the study does not provide a comprehensive
assessment of prediction uncertainty or transferability to other districts.

No probability-calibration analysis was performed. Internal calibration
could be explored using spatially separated training and validation
predictions, but estimates would be uncertain given the small number of
deposits and the very few positives in some folds. Moreover, calibration to
the 45:83 labelled sample would concern that selected sample and its
negative labels, not necessarily the probability of a VMS deposit in a study-area
cell. Reliable regional probabilities would require a clearly defined
prediction unit and depth, suitable independently evaluated outcomes, and
an assessment of sampling and negative-label uncertainty. Until then, the
map outputs are interpreted as relative prospectivity scores.

Feature-importance measures are also conditional on the fitted models,
input representations and evaluated locations. The subsequent SHAP
explanations of the final RF and XGBoost maps used the 128 training
locations as both the explanation sample and background; these locations
are not a representative sample of the study grid. Correlated predictors
and background choice affect SHAP values, which are neither causal effects
nor independent validation. The primary and nested-tuned Scenario 1 SHAP
explanations match because their final models use the same training data
and selected settings. Scenario 3 SHAP uses its generated-negative sample
rather than reviewed negatives, so differences from the primary and
Scenario 1 explanations combine changes in negative sample and fitted
model.

#### 5.3.2. Further studies

##### Independent validation

The current fitted models, predictor-processing protocol, target-selection
rules and evaluation metrics should be documented and frozen before
independent outcomes are examined. An initial step is to inventory deposit
or drillhole records that were not used in model development or earlier
evaluation, checking for duplicates, overlapping deposit records and
nearby training clusters. Where feasible, evaluation locations should be
separated geographically and/or temporally from the development data. Any
new predictor coverage and its availability at the intended prediction
time should be documented; changing the fitted models or evaluation rules
after inspecting outcomes would require a further independent test.

Alternatively, a prospective program could assess selected target zones
using pre-specified selection and testing procedures. Successful and
unsuccessful investigations, drilling effort and reasons for target
selection should all be recorded. Where practical, a comparison sample
outside the highest-ranked zones would help assess ranking performance and
selection effects. Independent evaluation should report deposit capture at
pre-specified area thresholds, discrimination metrics and appropriate
uncertainty, while recognizing that a selectively drilled or enriched
sample cannot by itself establish camp-wide prevalence or discovery rates.
An independent district-scale evaluation would be needed to assess
transferability beyond the Bathurst Mining Camp. A broader, pre-specified
search, for example using Optuna, could be evaluated within each spatial
training fold. Such a search would not replace independent validation and
could increase selection bias if its results were repeatedly assessed on
the same folds.

##### Spatial and predictor-processing sensitivity

Future internal evaluations should pre-specify spatial partitions and
separation distances appropriate to the intended deployment, and assess
sensitivity to stronger buffers and alternative partitions. Where survey
coverage would not be available in a prediction region, geochemical
interpolation, zero replacement, scaling, PCA and factor analysis could be
rebuilt within each training region, with predictor coverage and missingness
reported for held-out locations. This should be compared separately with
the full-survey setting rather than treated as a universal correction.
Generated-negative selection and its preprocessing should likewise be
restricted to information available under the specified deployment
scenario. These analyses would characterize sensitivity to data
availability and spatial dependence, but would not alone guarantee
leakage-free evaluation or replace independent outcomes.

##### Expanded geochemical coverage

Additional, spatially representative measurements of Bi, Cd, In, Mn, Sn
and Tl could improve coverage of the six elements excluded from the
core-feature models. Future sampling should document analytical methods,
detection limits, censored values and spatial coverage so that new and
existing measurements can be assessed for comparability. With adequate
coverage, the contribution of these elements, individually and in
multivariate summaries, could be reassessed using spatial evaluation and,
where available, independent validation. Improved coverage would permit a
more informative test; it would not by itself establish that these
elements improve predictions.

##### Geological and causal hypotheses

Further work should develop explicit geological hypotheses for the
relationships suggested by the models rather than treating SHAP or
permutation importance as proof of causation. For example, the loadings of
the important geochemical components and factors could be examined alongside
element correlations, lithology, alteration, glacial transport, sampling
coverage and exploration history. These factors may influence observed
geochemical or geophysical patterns and should be considered when
interpreting associations.

Hypotheses could then be assessed using independent geological mapping,
additional geochemical sampling, drill observations and other evidence
appropriate to the proposed mechanism. Where causal claims are intended,
the hypothesized causal direction, potential confounders and design
assumptions should be specified before testing; independent prediction
accuracy alone would not demonstrate causation. Fold-isolated geochemical
processing, label-quality review and additional spatial partitions would
also help characterize internal sensitivity, but would not substitute for
independent outcomes.

The present results therefore provide an exploratory framework for
camp-scale prioritization and geological investigation, not proof of
concealed mineralization or calibrated deposit probabilities.

## 6. Conclusions

Regional geophysical, geochemical and geological data support an
exploratory framework for prioritizing VMS follow-up in the Bathurst Mining
Camp, but spatial performance varied and adding geochemistry did not
consistently improve prediction over geophysics alone. Sensitivity
experiments showed that results depend on training-negative selection,
spatial partition, model and metric. The reviewed-drillhole strategy used
for the primary models remains defensible because it incorporates direct drillhole evidence,
although neither it nor the alternative strategies establish absence of
mineralization. The scenario comparisons are internal, exploratory
assessments, and independent outcomes and geological review are needed
before interpreting the mapped targets as discoveries.

Nested tuning of the easting-fold Scenario 1 and Scenario 3 models produced
mean ROC-AUC values of 0.711/0.703 and 0.654/0.707 for RF/XGBoost,
respectively; their pooled top-20% held-out capture was 60.0%/53.3% and
66.7%/71.1%, compared with 40.0%/31.1% for the primary spatial RF/XGBoost
models. These results cannot be interpreted as a direct performance gain
over the primary spatial folds because the geographic holdouts and
training-to-validation separation differ. Scenario 1's full-data models
matched the primary fit, whereas Scenario 3 used generated negatives and
selected a different RF setting. Its nested-tuned SHAP analysis ranked
interpolated zinc first for both models. All four strategies have full-data
prospectivity maps, top-10 SHAP summaries and individual-model RF and
XGBoost target layers. Scenarios 1 and 3 provide contrasting reviewed-label
and generated-negative interpretations, not a demonstrated pair of superior
strategies; Scenario 4 had the highest primary-fold RF mean ROC-AUC. These
fitted outputs are exploratory screens, not independent validation or proof
of mineralization. Independent outcomes and geological review remain
necessary.

---

### Source note for authors

- Verify public availability, access conditions and citations for each
  input dataset, and document the versions and processing needed to
  reproduce the analysis.
- Citations retained from the submitted introduction, including Franklin
  et al. (2005), Galley et al. (2007), Carranza and Laborte (2015) and
  Aitchison (1986), should be checked against the existing bibliography
  and formatted for the journal.
- Check the regional-setting references, including Rogers and van Staal
  (2003), van Staal et al. (2003), Goodfellow and McCutcheon (2003),
  Goodfellow (2007), Shives et al. (1997, 2003), Parkhill and Doiron
  (2003), and Thomas et al. (2000), against the bibliography and cited
  claims.
- References to incorporate into the manuscript bibliography:
  - Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for
    large-dimensional covariance matrices. *Journal of Multivariate
    Analysis*, 88, 365–411. https://doi.org/10.1016/S0047-259X(03)00096-4
  - Mahalanobis, P.C. (1936). On the generalized distance in statistics.
    *Proceedings of the National Institute of Sciences of India*, 2, 49–55.
    http://hdl.handle.net/10263/6765
  - McCutcheon, S.R. and Walker, J.A. (2019). Great Mining Camps of Canada
    7. The Bathurst Mining Camp, New Brunswick, Part 1: Geology and
    Exploration History. *Geoscience Canada*, 46, 137–154.
    https://doi.org/10.12789/geocanj.2019.46.150
  - McClenaghan, M.B. and Peter, J.M. (2013). *Till geochemical signatures
    of volcanogenic massive sulphide deposits in glaciated terrain: a
    summary of Canadian examples*. Geological Survey of Canada, Open File
    7354. https://doi.org/10.4095/292803
  - Natural Resources Canada (2024). Government of Canada releases updated
    critical minerals list.
    https://www.canada.ca/en/natural-resources-canada/news/2024/06/government-of-canada-releases-updated-critical-minerals-list.html
  - Parsa, M., Lentz, D.R. and Walker, J.A. (2023). Predictive modelling of
    prospectivity for VHMS mineral deposits, northeastern Bathurst Mining
    Camp, NB, Canada, using an ensemble regularization technique. *Natural
    Resources Research*, 32, 19–36.
    https://doi.org/10.1007/s11053-022-10133-9
  - Parsa, M. and Cumani, R. (2025). Class Label Representativeness in
    Machine Learning-Based Mineral Prospectivity Mapping. *Natural Resources
    Research*, 34, 1901–1925. https://doi.org/10.1007/s11053-025-10468-z
  - Roberts, D.R. et al. (2017). Cross-validation strategies for data with
    temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*,
    40, 913–929. https://doi.org/10.1111/ecog.02881
  - Ugalde, H., Morris, W.A. and van Staal, C. (2019). The Bathurst Mining
    Camp, New Brunswick: data integration, geophysical modelling, and
    implications for exploration. *Canadian Journal of Earth Sciences*, 56,
    433–451. https://doi.org/10.1139/cjes-2018-0048
- [Objective-by-objective consolidated results and full 30-zone table](objective_results_core11.md)
- [Predictor-group fold summaries](nested_predictor_groups_core11/summary.csv)
- [All-scenario predictor-group summaries](nested_predictor_groups_all_scenarios_core11/summary.csv)
  and [outer-fold results](nested_predictor_groups_all_scenarios_core11/outer_fold_metrics.csv).
- [Core-element PCA coefficients and factor loadings](geochem_features/geochem_core11_clr_loadings.csv)
- [Fold-wise integrated ROC-AUC and average precision](core11_success_assessment/auc_by_fold.csv)
- [Held-out and apparent classification metrics](core11_success_assessment/classification_at_area_cutoffs.csv)
- [Held-out permutation importance](nested_predictor_groups_core11/permutation_importance_summary.csv)
- [Final-model SHAP feature summary](core11_final_model_shap/feature_importance.csv)
- [Primary, Scenario 1 easting and Scenario 3 easting nested-tuning comparison](nested_model_comparison/nested_tuning_comparison.csv)
- [All four strategies: nested-tuning comparison under both fold schemes](nested_model_comparison/nested_tuning_all_scenarios.csv)
- Nested Scenario 2/4 outputs:
  [primary spatial folds](nested_scenarios_2_4_spatial_core11/) and
  [easting folds](nested_scenarios_2_4_easting_core11/).
- Scenario 2/4 top-10 SHAP and per-model target layers:
  [Scenario 2](nested_model_comparison/scenario2_easting/) and
  [Scenario 4](nested_model_comparison/scenario4_easting/).
- [Held-out capture at 10%, 20% and 30% whole-grid cutoffs](nested_model_comparison/success_rates/held_out_capture_at_10_20_30.csv)
  and [capture assessment metadata](nested_model_comparison/success_rates/metadata.json).
- [All four strategies: held-out capture under both fold schemes](nested_model_comparison/success_rates_all_scenarios/held_out_capture_at_10_20_30.csv)
  and [fold-level capture](nested_model_comparison/success_rates_all_scenarios/held_out_capture_by_fold.csv).
- Nested easting [outer-fold metrics](nested_negative_scenarios_easting_core11/outer_fold_metrics.csv),
  [outer predictions](nested_negative_scenarios_easting_core11/outer_predictions.csv)
  and [selected generated-negative cells](nested_negative_scenarios_easting_core11/generated_negative_selections.csv).
- Per-case top-10 SHAP results and target GeoPackages:
  [primary](nested_model_comparison/primary/),
  [Scenario 1 easting](nested_model_comparison/scenario1_easting/) and
  [Scenario 3 easting](nested_model_comparison/scenario3_easting/).
- Full-data score maps: [primary](preliminary_prospectivity_maps_core11/),
  [Scenario 1 easting](nested_negative_scenarios_easting_core11/final_models/scenario1/)
  and [Scenario 3 easting](nested_negative_scenarios_easting_core11/final_models/scenario3/).
- [Negative-removal sensitivity](negative_label_sensitivity_core11/summary.csv)
- Negative-selection sensitivity: Scenario 2
  [metrics](negative_strategy_scenario2_core11/summary.csv),
  [capture](negative_strategy_scenario2_core11/capture_summary.csv) and
  [diagnostics](negative_strategy_scenario2_core11/selection_diagnostics.csv);
  Scenario 3 [metrics](negative_strategy_scenario3_core11/summary.csv),
  [capture](negative_strategy_scenario3_core11/capture_summary.csv),
  [diagnostics](negative_strategy_scenario3_core11/selection_diagnostics.csv)
  and [geological coverage](negative_strategy_scenario3_core11/full_geological_coverage.csv);
  Scenario 4 [metrics](negative_strategy_scenario4_core11/summary.csv),
  [capture](negative_strategy_scenario4_core11/capture_summary.csv) and
  [diagnostics](negative_strategy_scenario4_core11/selection_diagnostics.csv).
- Easting-quantile sensitivity: [fold assignments](negative_strategy_scenario2_easting_quantile_core11/fold_assignments.csv),
  [fold diagnostics](negative_strategy_scenario2_easting_quantile_core11/fold_diagnostics.csv),
  Scenario 2 [metrics](negative_strategy_scenario2_easting_quantile_core11/summary.csv) and
  [capture](negative_strategy_scenario2_easting_quantile_core11/capture_summary.csv),
  Scenario 3 [metrics](negative_strategy_scenario3_easting_quantile_core11/summary.csv) and
  [capture](negative_strategy_scenario3_easting_quantile_core11/capture_summary.csv), and
  Scenario 4 [metrics](negative_strategy_scenario4_easting_quantile_core11/summary.csv) and
  [capture](negative_strategy_scenario4_easting_quantile_core11/capture_summary.csv).
- Additional fixed-model maps: Scenario 1
  [RF](scenario1_scenario3_fixed_maps_core11/scenario1_random_forest.png) and
  [XGBoost](scenario1_scenario3_fixed_maps_core11/scenario1_xgboost.png);
  Scenario 3 [RF](scenario1_scenario3_fixed_maps_core11/scenario3_random_forest.png)
  and [XGBoost](scenario1_scenario3_fixed_maps_core11/scenario3_xgboost.png).
  The corresponding GeoTIFFs, [metadata](scenario1_scenario3_fixed_maps_core11/metadata.json)
  and [Scenario 3 selected cells](scenario1_scenario3_fixed_maps_core11/scenario3_selected_cells.csv)
  are saved with the maps.
- Individual-model target layers: Scenario 1
  [RF](scenario1_scenario3_fixed_maps_core11/scenario1_targets/RF_targets.gpkg),
  [XGBoost](scenario1_scenario3_fixed_maps_core11/scenario1_targets/XGBoost_targets.gpkg)
  and [summary](scenario1_scenario3_fixed_maps_core11/scenario1_targets/summary.csv);
  Scenario 3 [RF](scenario1_scenario3_fixed_maps_core11/scenario3_targets/RF_targets.gpkg),
  [XGBoost](scenario1_scenario3_fixed_maps_core11/scenario3_targets/XGBoost_targets.gpkg)
  and [summary](scenario1_scenario3_fixed_maps_core11/scenario3_targets/summary.csv).
- Fixed-model SHAP results: Scenario 1
  [feature ranking](scenario1_scenario3_fixed_maps_core11/scenario1_shap/feature_importance.csv),
  [RF plot](scenario1_scenario3_fixed_maps_core11/scenario1_shap/random_forest_beeswarm.png)
  and [XGBoost plot](scenario1_scenario3_fixed_maps_core11/scenario1_shap/xgboost_beeswarm.png);
  Scenario 2
  [feature ranking](negative_strategy_scenario2_easting_quantile_core11/scenario2_shap/feature_importance.csv),
  [RF plot](negative_strategy_scenario2_easting_quantile_core11/scenario2_shap/random_forest_beeswarm.png)
  and [XGBoost plot](negative_strategy_scenario2_easting_quantile_core11/scenario2_shap/xgboost_beeswarm.png);
  Scenario 3
  [feature ranking](scenario1_scenario3_fixed_maps_core11/scenario3_shap/feature_importance.csv),
  [RF plot](scenario1_scenario3_fixed_maps_core11/scenario3_shap/random_forest_beeswarm.png)
  and [XGBoost plot](scenario1_scenario3_fixed_maps_core11/scenario3_shap/xgboost_beeswarm.png);
  Scenario 4
  [feature ranking](negative_strategy_scenario4_easting_quantile_core11/scenario4_shap/feature_importance.csv),
  [RF plot](negative_strategy_scenario4_easting_quantile_core11/scenario4_shap/random_forest_beeswarm.png)
  and [XGBoost plot](negative_strategy_scenario4_easting_quantile_core11/scenario4_shap/xgboost_beeswarm.png).
  Point contributions and metadata are saved alongside the rankings.
- Fixed-model shared-zone screens: Scenario 1
  [summary](scenario1_scenario3_fixed_maps_core11/scenario1_shared_targets/summary.csv),
  [top 10%](scenario1_scenario3_fixed_maps_core11/scenario1_shared_targets/shared_zones_top_10.gpkg),
  [top 20%](scenario1_scenario3_fixed_maps_core11/scenario1_shared_targets/shared_zones_top_20.gpkg)
  and [top 30%](scenario1_scenario3_fixed_maps_core11/scenario1_shared_targets/shared_zones_top_30.gpkg);
  Scenario 3
  [summary](scenario1_scenario3_fixed_maps_core11/scenario3_shared_targets/summary.csv),
  [top 10%](scenario1_scenario3_fixed_maps_core11/scenario3_shared_targets/shared_zones_top_10.gpkg),
  [top 20%](scenario1_scenario3_fixed_maps_core11/scenario3_shared_targets/shared_zones_top_20.gpkg)
  and [top 30%](scenario1_scenario3_fixed_maps_core11/scenario3_shared_targets/shared_zones_top_30.gpkg).
- [Withheld-region results](withheld_region_geochemistry_core11/summary.csv) and
  [coverage](withheld_region_geochemistry_core11/fold_coverage.csv)
- [Shared-zone summary](core11_shared_target_screen/summary.csv),
  [shortlist scenarios](core11_shortlist_threshold_sensitivity/scenario_summary.csv)
  and [reviewed zones](core11_selected_zone_review/selected_zones.csv)
