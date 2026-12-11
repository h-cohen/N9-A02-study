# E01_compositions — stats (part A)

## Stop conditions

- train/dev share 926 Freesound uploaders (official FSD50K split is not uploader-disjoint within dev; not re-split)

- eligible audio classes: 88
- COCO train2017 / val2017 images: 118287 / 5000
- audio split sizes: train 36796 / dev 4170 / test 10231
- vision split sizes: train 106248 / dev 12039 / test 5000
- background pool sizes: train 1195 / dev 126 / test 348

## Class pairs

- audio: 150 defined pairs, 38 overlapping (> q75), 38 separable (< q25)
- vision: 326 defined pairs, 81 overlapping (> q75), 90 separable (< q25), 74 undefined (no co-occurring images)

Note (vision): mask-touch scores are zero-inflated; if q25 == 0.0 then no pair is
strictly below the 25th percentile and the score-0 pairs are the de-facto separable set.

# Part B — controlled compositions

- audio factorial families: 16 (0 pairs skipped: pool too small)
- stationary inc1 classes: ['Cowbell', 'Walk_and_footsteps', 'Crackle']
- overhang renders: 36 (old class = Electric_guitar)
- vision composites: 16 (0 pair/split skipped)

# Part B — controlled compositions

- audio factorial families: 16 (0 pairs skipped: pool too small)
- stationary inc1 classes: ['Cowbell', 'Walk_and_footsteps', 'Crackle']
- overhang renders: 36 (old class = Electric_guitar)
- vision composites: 53 (0 pair/split skipped)

# Part B — controlled compositions

- audio factorial families: 16 (0 pairs skipped: pool too small)
- stationary inc1 classes: ['Cowbell', 'Walk_and_footsteps', 'Crackle']
- overhang renders: 36 (old class = Electric_guitar)
- vision composites: 53 (0 pair/split skipped)

# Part B — controlled compositions

- audio factorial families: 0 (76 pairs skipped: pool too small)
- stationary inc1 classes: ['Cowbell', 'Walk_and_footsteps', 'Crackle']
- overhang renders: 540 (old class = Electric_guitar)
- vision composites: 39740 (32 pair/split skipped)
