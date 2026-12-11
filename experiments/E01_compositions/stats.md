# E01_compositions — stats (part A)

## Hierarchy

- leaf count: 145 (README: 144)
- removed ontology edges: 11
- added smeared edges: 4
- ontology commit: d417d32bf59c711abb5910fd2f76a0eb44697991

- eligible audio classes: 90
- COCO train2017 / val2017 images: 118287 / 5000
- audio split sizes: train 36796 / dev 4170 / test 10231
- vision split sizes: train 106248 / dev 12039 / test 5000
- background pool sizes: train 1565 / dev 181 / test 390

## Class pairs

- audio: 150 defined pairs, 38 overlapping (> q75), 38 separable (<= q25, ties included)
- vision: 326 defined pairs, 81 overlapping (> q75), 90 separable (<= q25, ties included), 74 undefined (no co-occurring images)

# Part B — controlled compositions (source-reuse amendment)

- audio factorial families: 6080 (0 pair/split skipped)
- stationary inc1 classes: ['Walk_and_footsteps', 'Subway_and_metro_and_underground', 'Crumpling_and_crinkling']
- overhang renders: 540 (0 classes skipped; old class = Electric_guitar)
- vision composites: 43598 (0 pair/split skipped)

## Source reuse (bootstrap groups; distinct sources + max reuse per role)
- audio/o: distinct min=15 med=40.0, max_reuse min=1 med=1.0
- audio/n: distinct min=15 med=28.0, max_reuse min=1 med=2.0
- audio/bg: distinct min=40 med=40.0, max_reuse min=1 med=1.0
- overhang/o: distinct min=30 med=30.0, max_reuse min=1 med=1.0
- overhang/n: distinct min=15 med=30.0, max_reuse min=1 med=1.0
- vision/donor: distinct min=9 med=40.0, max_reuse min=1 med=1.0
- vision/host: distinct min=40 med=40.0, max_reuse min=1 med=1.0
