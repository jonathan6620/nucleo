# C05 precision diagnosis

Bothdiagnosticcells completedandall 36 retainedfilesverified, including22tensorsnapshots. All sixlastblockstagesfromtheidenticaloriginalprefix47 inputpassedtheexistingmixedlimits. Exactcontrols provedthatstagedoriginal/fullforward andstagednative/fullnative produceidenticaloutputs.

| N | Native48 pairRMS | Original-last-blockhybridRMS | Clean-inputlastblockRMS |
|---|---:|---:|---:|
|128|1.707%|1.799%|0.862%|
|256|1.812%|1.914%|0.907%|

The1%gate remainsunchanged. Lastblockreplacementdoesnotresolve accumulateddrift. No timingswerecollected. C06willtestBF16update-rounding boundaries throughoutthe stack.
