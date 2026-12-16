# depth-1: depth convergence

- Date: 2026-12-16
- Engine: Stockfish 19
- Note: Depth convergence: root eval at depths 20/25/30/35/40 plus a repeat at 30. Stratified by |root eval| at S2 depth 30 (518; 10 each at <=10, 18-32, 40-58, 60-110 cp; 9 sharp).
- Ids: 50

## Coverage

| depth | repeat | ids searched |
| --- | --- | --- |
| 40 | 0 | 29 |
| 35 | 0 | 50 |
| 30 | 0 | 50 |
| 30 | 1 | 50 |
| 25 | 0 | 50 |
| 20 | 0 | 50 |

## Error against the deepest available depth (best move, White POV)

Mate scores are left out of the cp errors and count as +-10000 for verdicts.

| depth | ids compared | median abs dcp | p90 abs dcp | same best move % | flips at +-25 | flips at +-50 | median time s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 50 | 10.5 | 20.0 | 60 | 9 | 9 | 32.4 |
| 25 | 50 | 5.5 | 17.0 | 62 | 8 | 5 | 158.6 |
| 30 | 50 | 7.0 | 13.0 | 60 | 6 | 4 | 565.5 |
| 35 | 29 | 6.0 | 11.0 | 90 | 9 | 2 | 1487.3 |
| 40 | - | - | - | - | - | - | 867.1 |

## Repeat noise

| depth | pairs | median abs dcp | p90 abs dcp | identical searches |
| --- | --- | --- | --- | --- |
| 30 | 50 | 0.0 | 0.0 | 50 |

## Conclusion

- Depth 40 is available for 29 of 50 ids; the other ids are compared with their deepest available depth.
- Depth 30 changes the +-25 verdict for 6 of 50 positions compared with the deepest available depth.
- Depth 30 changes the +-50 verdict for 4 of 50 positions compared with the deepest available depth.
- Depth 30 picks a different best move than the deepest available depth for 20 of 50 positions.
- Median |dcp| of depth 30 against the deepest depth is 7.0 cp (p90 13.0), above the measured run-to-run noise of 4 cp.
- Smallest tested depth with median |dcp| <= 4 cp against the deepest depth: none.
- Repeat noise at depth 30: median 0.0 cp (p90 0.0); 50 of 50 repeats searched exactly the same nodes.
