# Training label coverage checked before fitting

The 1,536 gallery entries include 59 distinct intent labels, each appearing at least twice. There are no examples of cooking_query. No additional gallery records are drawn. A nearest-centroid rule is defined only for the 59 represented classes. All label scoring retains all 60 classes, as do the indicator matrix and the archived kernel head. Missing-class test examples count as errors when a retrieval rule must return a label from the bank. This is measured again by the independent verifier.
