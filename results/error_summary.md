# Error analysis: 76 missed groups, 20 val puzzles


## Missed by st_single (pretrained) (71 labeled)

| cause | yellow | green | blue | purple | total |
|---|---|---|---|---|---|
| wordplay | 0 | 0 | 0 | 14 | 14 |
| trivia | 1 | 2 | 4 | 2 | 9 |
| red_herring | 2 | 5 | 4 | 1 | 12 |
| rare_word | 8 | 6 | 5 | 2 | 21 |
| multi_word | 0 | 0 | 1 | 0 | 1 |
| vague_category | 4 | 3 | 4 | 1 | 12 |
| other | 0 | 0 | 2 | 0 | 2 |

## Missed by trained (67 labeled)

| cause | yellow | green | blue | purple | total |
|---|---|---|---|---|---|
| wordplay | 0 | 0 | 0 | 13 | 13 |
| trivia | 2 | 2 | 4 | 2 | 10 |
| red_herring | 2 | 5 | 3 | 1 | 11 |
| rare_word | 8 | 7 | 3 | 2 | 20 |
| vague_category | 3 | 3 | 4 | 1 | 11 |
| other | 0 | 0 | 2 | 0 | 2 |

## Fixed by training (st_single missed, trained solved) (9 labeled)

| cause | yellow | green | blue | purple | total |
|---|---|---|---|---|---|
| wordplay | 0 | 0 | 0 | 1 | 1 |
| red_herring | 0 | 2 | 1 | 0 | 3 |
| rare_word | 1 | 0 | 2 | 0 | 3 |
| multi_word | 0 | 0 | 1 | 0 | 1 |
| vague_category | 1 | 0 | 0 | 0 | 1 |

## Broken by training (st_single solved, trained missed) (5 labeled)

| cause | yellow | green | blue | purple | total |
|---|---|---|---|---|---|
| trivia | 1 | 0 | 0 | 0 | 1 |
| red_herring | 0 | 2 | 0 | 0 | 2 |
| rare_word | 1 | 1 | 0 | 0 | 2 |
