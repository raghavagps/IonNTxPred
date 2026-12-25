IonNTxPred - datasets used in:
Rathore AS, Jain S, Mehta NK, Raghava GPS. A PLM-based method for predicting
protein ion channel modulators for drug discovery and safety evaluation.
Protein Science. 2026;35(7):e70689. https://doi.org/10.1002/pro.70689

CONTENTS
--------
Eight CSV files, one per channel class and partition, each with three columns:

  SeqID     identifier ("Pseq_<class>_tr/te_N" = modulator, "Nontoxic_tr/teN" = non-modulator)
  Sequence  protein sequence, standard 20 amino acids only
  Label     1 = ion channel modulator, 0 = non-modulator

  na_train.csv       512 positive   1643 negative   2155 total
  na_test.csv        128 positive    411 negative    539 total
  k_train.csv        433 positive   1643 negative   2076 total
  k_test.csv         109 positive    411 negative    520 total
  ca_train.csv       294 positive   1643 negative   1937 total
  ca_test.csv         74 positive    411 negative    485 total
  other_train.csv    403 positive   1643 negative   2046 total
  other_test.csv     101 positive    411 negative    512 total

Totals per channel class (train + independent):

  Na+     640 modulators   2054 non-modulators   2694 sequences
  K+      542 modulators   2054 non-modulators   2596 sequences
  Ca2+    368 modulators   2054 non-modulators   2422 sequences
  Other   504 modulators   2054 non-modulators   2558 sequences

NOTES ON DATASET DESIGN
-----------------------
1. The negative set is NOT balanced per channel class. A single pool of 2,054
   non-modulators was sampled to match the TOTAL number of positives summed over
   all four classes (640 + 542 + 368 + 504 = 2054), and that same pool serves as
   the negative set for each channel-specific model. See Methods, section 2.1.2.
   For Ca2+ this gives 368 positives against 2,054 negatives, not 368 against 368.

2. These counts can be confirmed from the confusion matrices in Supplementary
   Table S3 of the paper, e.g. for Ca2+: TP 289 + FN 79 = 368 positives and
   TN 1816 + FP 238 = 2054 negatives.

3. Redundancy removal: CD-HIT at 90% identity within the positive sets, then
   CD-HIT at 40% identity to form clusters (115 Na+, 142 K+, 102 Ca2+, 110 other).
   The same 40% threshold was applied to the negatives.

4. The train/independent split (80/20) was made at the level of whole CD-HIT 40%
   clusters, not individual sequences, so no cluster is divided between the two
   partitions. Re-partitioning the pooled sequences at random will therefore NOT
   reproduce the figures reported in the paper.

5. The training partition was further divided into five folds for cross-validation,
   again keeping clusters intact.

6. The same sequence may appear in more than one channel class: 94 sequences are
   shared between K+ and Ca2+, 81 between Na+ and K+, 42 between Na+ and Ca2+, and
   43 are common to all three. These moonlighting toxins were retained deliberately.

These CSV files contain exactly the same sequences, labels and partitions as the
FASTA files on https://webs.iiitd.edu.in/raghava/ionntxpred/download.php
