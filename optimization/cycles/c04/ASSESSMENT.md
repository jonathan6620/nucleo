# C04 attention assessment

All24semanticcases andbothactualblockcases passed, including fixedFP32equivalence andresident-memorychecks. AtN256, baseline/candidatepairedmedian1.1001 indicatesabout10%improvement; N128ratio0.9331 indicatesregression. KeepN128baseline andextendN256toactual48-layerpairedtest beforeselectingit.

This doesnotfix theproductionmixed48-layerfailure orvalidatefull1434token/full-foldspeed. All 22 retainedfiles verified.
