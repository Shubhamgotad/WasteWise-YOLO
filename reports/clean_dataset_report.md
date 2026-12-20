# Clean dataset preparation report

Source: `datasets/multitrash` (original train/valid/test split).
Only existing non-empty labels were copied; no generated annotations were used.

| Split | Source images | Included images | Empty-label exclusions | Missing-label exclusions | Annotations |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 3113 | 2242 | 871 | 0 | 13467 |
| valid | 889 | 671 | 218 | 0 | 3667 |
| test | 445 | 319 | 126 | 0 | 1860 |

## Class distribution by split (annotation/polygon count)

| ID | Class | Train | Valid | Test | Total |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | aluminum | 1145 | 382 | 117 | 1644 |
| 1 | biowaste | 131 | 35 | 17 | 183 |
| 2 | cardboard | 848 | 231 | 104 | 1183 |
| 3 | egg shell | 75 | 33 | 7 | 115 |
| 4 | facemask | 210 | 56 | 39 | 305 |
| 5 | food | 195 | 58 | 32 | 285 |
| 6 | food wrapper | 1044 | 269 | 136 | 1449 |
| 7 | fruit peels | 191 | 94 | 35 | 320 |
| 8 | glass | 44 | 8 | 0 | 52 |
| 9 | glass bottle | 1332 | 232 | 156 | 1720 |
| 10 | metal | 309 | 75 | 50 | 434 |
| 11 | paper | 1070 | 433 | 138 | 1641 |
| 12 | paper container | 61 | 28 | 23 | 112 |
| 13 | pet bottle | 620 | 155 | 39 | 814 |
| 14 | plastic | 187 | 63 | 52 | 302 |
| 15 | plastic bag | 698 | 247 | 111 | 1056 |
| 16 | plastic bottle | 597 | 155 | 113 | 865 |
| 17 | plastic container | 945 | 269 | 132 | 1346 |
| 18 | plastic sachet | 894 | 226 | 173 | 1293 |
| 19 | plastic straw | 224 | 47 | 43 | 314 |
| 20 | rubber | 2 | 0 | 0 | 2 |
| 21 | shoe | 14 | 7 | 3 | 24 |
| 22 | slipper | 40 | 19 | 26 | 85 |
| 23 | styrofoam | 895 | 182 | 144 | 1221 |
| 24 | treeleaves | 791 | 103 | 29 | 923 |
| 25 | uht carton | 147 | 35 | 17 | 199 |
| 26 | vegetable peels | 617 | 171 | 96 | 884 |
| 27 | wastecloth | 14 | 12 | 3 | 29 |
| 28 | wrapper | 127 | 42 | 25 | 194 |
