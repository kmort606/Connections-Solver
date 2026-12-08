# Error analysis: 76 missed groups, 20 val puzzles


## Missed by st_single (pretrained) (71 labeled)

| cause | yellow | green | blue | purple | total |
|---|---|---|---|---|---|
| wordplay | 0 | 0 | 0 | 15 | 15 |
| trivia | 1 | 2 | 5 | 2 | 10 |
| red_herring | 6 | 7 | 5 | 3 | 21 |
| rare_word | 5 | 4 | 4 | 0 | 13 |
| multi_word | 0 | 0 | 1 | 0 | 1 |
| vague_category | 3 | 3 | 3 | 0 | 9 |
| other | 0 | 0 | 2 | 0 | 2 |

## Missed by trained (67 labeled)

| cause | yellow | green | blue | purple | total |
|---|---|---|---|---|---|
| wordplay | 0 | 0 | 0 | 14 | 14 |
| trivia | 2 | 2 | 5 | 2 | 11 |
| red_herring | 6 | 9 | 4 | 3 | 22 |
| rare_word | 5 | 4 | 2 | 0 | 11 |
| vague_category | 2 | 2 | 3 | 0 | 7 |
| other | 0 | 0 | 2 | 0 | 2 |

## Fixed by training (st_single missed, trained solved) (9 labeled)

| cause | yellow | green | blue | purple | total |
|---|---|---|---|---|---|
| wordplay | 0 | 0 | 0 | 1 | 1 |
| red_herring | 0 | 1 | 1 | 0 | 2 |
| rare_word | 1 | 0 | 2 | 0 | 3 |
| multi_word | 0 | 0 | 1 | 0 | 1 |
| vague_category | 1 | 1 | 0 | 0 | 2 |

## Broken by training (st_single solved, trained missed) (5 labeled)

| cause | yellow | green | blue | purple | total |
|---|---|---|---|---|---|
| trivia | 1 | 0 | 0 | 0 | 1 |
| red_herring | 0 | 3 | 0 | 0 | 3 |
| rare_word | 1 | 0 | 0 | 0 | 1 |

## Missed groups never attempted (no wrong guess used 2+ of its words)

| system | missed | never attempted |
|---|---|---|
| st_single | 71 | 34 (48%) |
| trained | 67 | 26 (39%) |
