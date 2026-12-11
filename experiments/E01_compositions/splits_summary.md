# E01_compositions — splits summary (part A)

## Split decision (research-lead 2026-12-11)

- Official FSD50K split **kept as-is** (not re-split).

## Source disjointness (FSD50K)

- train clips: 36796; dev clips: 4170; test clips: 10231
- train/dev shared Freesound uploaders: 926
- dev/eval shared Freesound uploaders: 0
- **Limitation (accepted, not a stop condition):** train/dev are not uploader-disjoint (926 shared uploaders); the grouped bootstrap must account for it.

## Hierarchy (smeared labels, 99% rule)

- leaf count: 145 (README: 144)
- removed ontology edges: 11; added smeared edges: 4

## Audio class order (50 classes, seed-0 shuffle)

- phase 0 [base] Organ (train 266 / dev 41 / test 25 stems)
- phase 0 [base] Zipper_(clothing) (train 244 / dev 41 / test 85 stems)
- phase 0 [base] Dishes_and_pots_and_pans (train 191 / dev 17 / test 36 stems)
- phase 0 [base] Trumpet (train 504 / dev 75 / test 48 stems)
- phase 0 [base] Piano (train 677 / dev 89 / test 60 stems)
- phase 0 [base] Snare_drum (train 631 / dev 78 / test 49 stems)
- phase 0 [base] Rattle_(instrument) (train 196 / dev 33 / test 50 stems)
- phase 0 [base] Thump_and_thud (train 239 / dev 37 / test 46 stems)
- phase 0 [base] Camera (train 254 / dev 46 / test 68 stems)
- phase 0 [base] Squeak (train 226 / dev 16 / test 26 stems)
- phase 0 [base] Bowed_string_instrument (train 1841 / dev 80 / test 106 stems)
- phase 0 [base] Female_speech_and_woman_speaking (train 313 / dev 15 / test 42 stems)
- phase 0 [base] Harp (train 149 / dev 27 / test 40 stems)
- phase 0 [base] Train (train 245 / dev 42 / test 37 stems)
- phase 0 [base] Coin_(dropping) (train 333 / dev 62 / test 41 stems)
- phase 0 [base] Knock (train 150 / dev 31 / test 52 stems)
- phase 0 [base] Cough (train 208 / dev 38 / test 49 stems)
- phase 0 [base] Whoosh_and_swoosh_and_swish (train 225 / dev 35 / test 65 stems)
- phase 0 [base] Electric_guitar (train 399 / dev 56 / test 136 stems)
- phase 0 [base] Thunder (train 251 / dev 27 / test 16 stems)
- phase 0 [base] Tambourine (train 188 / dev 33 / test 39 stems)
- phase 0 [base] Bass_guitar (train 259 / dev 51 / test 45 stems)
- phase 0 [base] Crash_cymbal (train 171 / dev 29 / test 55 stems)
- phase 0 [base] Gunshot_and_gunfire (train 283 / dev 54 / test 104 stems)
- phase 0 [base] Cutlery_and_silverware (train 190 / dev 36 / test 46 stems)
- phase 0 [base] Run (train 192 / dev 26 / test 39 stems)
- phase 0 [base] Tearing (train 214 / dev 37 / test 63 stems)
- phase 0 [base] Wind_instrument_and_woodwind_instrument (train 2458 / dev 85 / test 69 stems)
- phase 0 [base] Acoustic_guitar (train 355 / dev 62 / test 92 stems)
- phase 0 [base] Crackle (train 149 / dev 16 / test 32 stems)
- phase 1 [inc1] Chewing_and_mastication (train 146 / dev 25 / test 51 stems)
- phase 1 [inc1] Walk_and_footsteps (train 275 / dev 28 / test 46 stems)
- phase 1 [inc1] Slam (train 201 / dev 19 / test 48 stems)
- phase 1 [inc1] Subway_and_metro_and_underground (train 229 / dev 28 / test 15 stems)
- phase 1 [inc1] Crumpling_and_crinkling (train 165 / dev 26 / test 66 stems)
- phase 2 [inc2] Bark (train 340 / dev 54 / test 44 stems)
- phase 2 [inc2] Burping_and_eructation (train 181 / dev 31 / test 70 stems)
- phase 2 [inc2] Screaming (train 173 / dev 33 / test 77 stems)
- phase 2 [inc2] Male_speech_and_man_speaking (train 302 / dev 33 / test 72 stems)
- phase 2 [inc2] Fireworks (train 303 / dev 57 / test 36 stems)
- phase 3 [inc3] Hi-hat (train 376 / dev 63 / test 71 stems)
- phase 3 [inc3] Splash_and_splatter (train 186 / dev 29 / test 30 stems)
- phase 3 [inc3] Cowbell (train 144 / dev 18 / test 45 stems)
- phase 3 [inc3] Fart (train 464 / dev 64 / test 83 stems)
- phase 3 [inc3] Shatter (train 300 / dev 47 / test 38 stems)
- phase 4 [inc4] Writing (train 211 / dev 36 / test 62 stems)
- phase 4 [inc4] Gong (train 175 / dev 30 / test 62 stems)
- phase 4 [inc4] Scratching_(performance_technique) (train 199 / dev 28 / test 57 stems)
- phase 4 [inc4] Clapping (train 289 / dev 39 / test 35 stems)
- phase 4 [inc4] Wind (train 206 / dev 27 / test 24 stems)

## Vision (COCO) class order (VOC-first)

- phase 0 [base] airplane
- phase 0 [base] bicycle
- phase 0 [base] bird
- phase 0 [base] boat
- phase 0 [base] bottle
- phase 0 [base] bus
- phase 0 [base] car
- phase 0 [base] cat
- phase 0 [base] chair
- phase 0 [base] cow
- phase 0 [base] dining table
- phase 0 [base] dog
- phase 0 [base] horse
- phase 0 [base] motorcycle
- phase 0 [base] person
- phase 0 [base] potted plant
- phase 0 [base] sheep
- phase 0 [base] couch
- phase 0 [base] train
- phase 0 [base] tv
- phase 0 [base] apple
- phase 0 [base] backpack
- phase 0 [base] banana
- phase 0 [base] baseball bat
- phase 0 [base] baseball glove
- phase 0 [base] bear
- phase 0 [base] bed
- phase 0 [base] bench
- phase 0 [base] book
- phase 0 [base] bowl
- phase 0 [base] broccoli
- phase 0 [base] cake
- phase 0 [base] carrot
- phase 0 [base] cell phone
- phase 0 [base] clock
- phase 0 [base] cup
- phase 0 [base] donut
- phase 0 [base] elephant
- phase 0 [base] fire hydrant
- phase 0 [base] fork
- phase 1 [inc1] frisbee
- phase 1 [inc1] giraffe
- phase 1 [inc1] hair drier
- phase 1 [inc1] handbag
- phase 1 [inc1] hot dog
- phase 1 [inc1] keyboard
- phase 1 [inc1] kite
- phase 1 [inc1] knife
- phase 1 [inc1] laptop
- phase 1 [inc1] microwave
- phase 2 [inc2] mouse
- phase 2 [inc2] orange
- phase 2 [inc2] oven
- phase 2 [inc2] parking meter
- phase 2 [inc2] pizza
- phase 2 [inc2] refrigerator
- phase 2 [inc2] remote
- phase 2 [inc2] sandwich
- phase 2 [inc2] scissors
- phase 2 [inc2] sink
- phase 3 [inc3] skateboard
- phase 3 [inc3] skis
- phase 3 [inc3] snowboard
- phase 3 [inc3] spoon
- phase 3 [inc3] sports ball
- phase 3 [inc3] stop sign
- phase 3 [inc3] suitcase
- phase 3 [inc3] surfboard
- phase 3 [inc3] teddy bear
- phase 3 [inc3] tennis racket
- phase 4 [inc4] tie
- phase 4 [inc4] toaster
- phase 4 [inc4] toilet
- phase 4 [inc4] toothbrush
- phase 4 [inc4] traffic light
- phase 4 [inc4] truck
- phase 4 [inc4] umbrella
- phase 4 [inc4] vase
- phase 4 [inc4] wine glass
- phase 4 [inc4] zebra

## Vision split sizes

- train2017: 118287 -> train 106248 / dev 12039 (sha1 hash)
- val2017 (test): 5000
