================================================================================
IonNTxPred - DATASETS
Prediction of protein ion channel modulators
https://webs.iiitd.edu.in/raghava/ionntxpred/
================================================================================

CITATION
--------
Rathore AS, Jain S, Mehta NK, Raghava GPS.
A PLM-based method for predicting protein ion channel modulators for drug
discovery and safety evaluation.
Protein Science. 2026;35(7):e70689.  https://doi.org/10.1002/pro.70689

Please cite this paper if you use these datasets.


FILES
-----
  na_complete.fasta       sodium (Na+) channel dataset
  k_complete.fasta        potassium (K+) channel dataset
  ca_complete.fasta       calcium (Ca2+) channel dataset
  other_complete.fasta    other ion channel dataset
                          (chloride channels, ionotropic glutamate receptors,
                           acetylcholine receptors, and others)

Each file contains the complete dataset for one channel class: both classes
(modulator and non-modulator) and both partitions (training and independent).


HEADER FORMAT
-------------
  >Training_dataset {id: Modulator_12} {fun: Na+ Channel Impairing Toxins} {src: UniProt} {len: 22} {exp: Validated}
  >Independent_dataset {id: Non-moduator__37} {src: UniProt} {len: 66} {exp: Validated}

  field 1        partition:  Training_dataset  or  Independent_dataset
  {id: ...}      CLASS and serial number:
                   Modulator_N       = positive (ion channel modulator)
                   Non-moduator__N   = negative (non-modulator)
  {fun: ...}     channel class; present on positive entries only
  {src: ...}     source database (UniProt)
  {len: ...}     sequence length in residues
  {exp: ...}     evidence level (Validated = experimentally validated)

  IMPORTANT: the class label is carried by the {id: ...} field, NOT by the
  partition name. "Training_dataset" and "Independent_dataset" describe the
  train/test split only; each partition contains both positives and negatives.
  Counting positives from one partition and treating the remainder as negative
  will double-count the positives held out in the other partition.

  NOTE: the negative identifier is spelled "Non-moduator" (missing the letter
  "l"). A search for "Non-modulator" will return no matches. To select the
  negatives reliably, take the entries whose {id: ...} field does not begin
  with "Modulator".


DATASET COMPOSITION
-------------------
                  MODULATORS            NON-MODULATORS           TOTAL
  Dataset    training  independent   training  independent
  --------------------------------------------------------------------
  Na+            512         128        1643        411          2694
  K+             433         109        1643        411          2596
  Ca2+           294          74        1643        411          2422
  Other          403         101        1643        411          2558

  Totals per class:
    Na+     640 modulators + 2054 non-modulators = 2694 sequences
    K+      542 modulators + 2054 non-modulators = 2596 sequences
    Ca2+    368 modulators + 2054 non-modulators = 2422 sequences
    Other   504 modulators + 2054 non-modulators = 2558 sequences

  Sequence length ranges (residues):
    Na+     modulators 12-162    K+     modulators 13-262
    Ca2+    modulators 13-242    Other  modulators 11-148
    non-modulators 41-262 (the same 2054 sequences in every file)


THE NEGATIVE SET IS SHARED AND IS NOT BALANCED PER CLASS
--------------------------------------------------------
This is the most frequent source of confusion, so it is stated explicitly.

A single pool of 2,054 non-modulators was sampled to match the TOTAL number of
positives summed over all four channel classes:

    640 (Na+) + 542 (K+) + 368 (Ca2+) + 504 (Other) = 2054

The same 2,054 non-modulators then serve as the negative set for every
channel-specific model. The negatives were deliberately NOT balanced against
each class individually, in order to preserve biological realism. See Methods,
Section 2.1.2 of the paper.

Consequently, the Ca2+ model was trained and evaluated on 368 positives against
2,054 negatives - not 368 against 368. The same applies to the other classes.
These counts can be confirmed from the confusion matrices in Supplementary
Table S3 of the paper; for Ca2+, TP 289 + FN 79 = 368 positives and
TN 1816 + FP 238 = 2054 negatives.


HOW THE DATASETS WERE BUILT
---------------------------
1. Positives were retrieved from UniProtKB/Swiss-Prot Tox-Prot with the query
   "KW-0872 reviewed:true", giving 2,886 sequences. After removal of
   non-canonical amino acids, duplicates and length outliers, 2,827 unique
   sequences remained, annotated as sodium (1,087), potassium (850) and
   calcium (593) channel modulators, with 817 acting on other ion channels.
   Sequences acting on more than one channel appear in every relevant class.

2. Negatives were retrieved from UniProt with the query
   "NOT toxin NOT neurotoxin reviewed:true", giving an initial pool of
   566,303 non-toxic sequences after the same preprocessing.

3. CD-HIT at 90% identity was applied within each positive class, leaving
   640 Na+, 542 K+, 368 Ca2+ and 504 other channel modulators.

4. CD-HIT at 40% identity was then applied to form clusters:
   115 (Na+), 142 (K+), 102 (Ca2+) and 110 (other). The same 40% threshold
   was applied to the negatives, yielding the 2,054 representatives, each of
   which is a singleton cluster.


TRAIN / INDEPENDENT SPLIT - PLEASE READ BEFORE BENCHMARKING
-----------------------------------------------------------
The 80/20 split was made at the level of whole CD-HIT 40% clusters, not
individual sequences. Every cluster lies entirely within either the training
set or the independent set, so no two sequences sharing more than 40% identity
with a common representative are separated across the two partitions.

This has two practical consequences:

  * Re-partitioning the pooled sequences at random, even at the same 80/20
    ratio, will NOT reproduce the results reported in the paper. A random split
    places related sequences on both sides and yields optimistically biased
    figures.

  * The independent set contains more clusters than the training set in three
    of the four classes (for example 71 against 44 for Na+), despite holding
    only 20% of the sequences. This is expected: the large clusters were
    assigned to training and the many singleton clusters to the independent
    set.

For model development the training partition was further divided into five
non-overlapping folds for cross-validation, again keeping clusters intact.


MOONLIGHTING SEQUENCES
----------------------
Some modulators act on more than one channel type and therefore appear in more
than one file: 94 sequences are shared between the K+ and Ca2+ datasets,
81 between Na+ and K+, 42 between Na+ and Ca2+, and 43 are common to all three.
These were retained rather than discarded. If you pool the four files, remove
duplicates before counting.


CONTACT
-------
Prof. Gajendra P. S. Raghava
Department of Computational Biology
Indraprastha Institute of Information Technology, Okhla Phase III
New Delhi 110020, India
raghava@iiitd.ac.in
