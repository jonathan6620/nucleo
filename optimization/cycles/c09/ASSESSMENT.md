# C09 current-stream LayerNorm and graphs

Both crop sizes pass bitwise original/stream/graph controls across48 trained layers. The retry also passes all allocation and trace gates.

| Tokens | Paired eager/graph speed | Setup | Median paired saving | Setup break-even |
| --- | --- | --- | --- | --- |
| 128 | 1.1368 | 1.161 s | 23.67 ms | 50 calls |
| 256 | 0.9959 | 4.283 s | -3.79 ms | No observed saving calls |

The setup break-even divides measured warmup/capture/priming cost by median paired steady-state saving. It is an illustration for these repeated cropped calls, not a complete-prediction result. Graphs must be destroyed before the owning AMP/cache scope ends. No production backend is promoted.

The first N256 attempt passed numerical controls but failed an allocation gate. Its benchmark retained previous outputs inconsistently with warmup. V2 discards them consistently; both sizes then pass unchanged gates. Both attempts are retained and all 29 listed files passed SHA256/size verification.
