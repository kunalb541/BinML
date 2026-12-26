# Paired Roman and Rubin simulation

When do two views of one source help classify it? This offline experiment compares synthetic light curves from both instruments. It has no connection to broker ingestion, frozen weights or the paper’s validation. These are full histories from a balanced generator. They cannot establish early warning performance or real survey accuracy.

## Reproduce the comparison

Use Python with NumPy, scikit-learn and joblib. Run the following from the repository root. Choose new output directories. The three runs take about 200 MB combined.

~~~sh
python3 experimental/roman_rubin/paired.py results/paired-standard --seed 20261226 --train 1200 --test 300
python3 experimental/roman_rubin/paired.py results/paired-mixed --seed 20261226 --train 1200 --test 300 --mixed
python3 experimental/roman_rubin/paired.py results/paired-diverse --seed 20261226 --train 1200 --test 300 --diverse
python3 -m pytest tests/test_paired_experiment.py -q
~~~

Each run fits three Extra Trees classifiers of 128 trees each. One sees Roman features, one sees Rubin features and the third concatenates both vectors. A fourth prediction averages the first two score vectors. Scores are uncalibrated. When one instrument is missing, use the available instrument alone. Fusion requires unique, identically ordered keys for both views.

Both instruments observe a shared source function, including one stochastic path for AGN-like variability. A thinned 72-day Roman sequence uses F087, F146 and F213. Rubin has six optical filters and a 180-day window ending on the same day. These schedules assume overlapping fields. Residuals have arbitrary units. The amplitude law is approximate. The ten families include a steady baseline, RR Lyrae, eclipsing binaries, long-period variables, dwarf novae, flares, point lenses, transits, supernova-like pulses and AGN-like variability. Several families share a shape with different timescales.

Each survey contributes sampling, quality, uncertainties, signed signal-to-noise statistics, temporal structure and per-band variability. Source identifiers, truth parameters and the visibility diagnostic are excluded from features. Splits have disjoint random streams. Training recipes share examples. The test rows are identical across recipes.

| Test set | Conditions |
| --- | --- |
| Standard | Isolated events peak during the infrared window. Template offsets are small. |
| Adverse | More missing data, unflagged defects, larger offsets, lower infrared cadence and noise above quoted errors. |
| Window and reference | Centers span both windows. Subtract a random noiseless sample in each band. Some peaks fall outside Roman coverage. |

Standard training uses nominal conditions. Mixed training alternates standard and adverse examples. Diverse training cycles through all four combinations of noise regime and window plus reference regime. Use a per-class training count divisible by four for equal weights.

## Inspect the artifacts

Each JSON report records versions, labels, feature order, confusion matrices with true class in rows, accuracy, macro-F1 and paired intervals. The bootstrap resamples sources within class for a fixed fitted model. The non-flat visibility check counts sources with two unflagged noiseless residuals of at least five nominal errors in absolute value. That is a sampling diagnostic.

Compressed NumPy files contain source keys, labels, visibility, feature vectors and test predictions. Each row index is the per-class index times ten plus the class index. The simulator can regenerate the measurements from the same code, library versions, seed, recipe, split, per-class index and label. The fitted models stay in a local joblib file. Only load trusted models generated in your own environment.

Before using real data, verify sky overlap, cadence, blending, reference images, calibration, cross-survey identity, independent labels and behavior with missing observations. Evaluate abstentions and class-specific losses on unseen fields. This prototype does not simulate calibrated images or use real catalog attributes.
