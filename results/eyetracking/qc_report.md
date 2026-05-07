# Eye-tracking QC report

- n_raw (after subject exclusion): 60480
- n_after_base_filters (correct + outlier==0 + dist_rep<=max): 54041
- n_subjects: 21

## QC before cleaning
| column                  |     n |   missing_frac |           min |     median |       max |
|:------------------------|------:|---------------:|--------------:|-----------:|----------:|
| rt                      | 60480 |      0         |     0.0250153 |   0.974244 |    4.0051 |
| tar_latency             | 50602 |      0.163327  | -1318         | 387        | 3963      |
| dist_latency            | 18769 |      0.689666  | -1141         | 240        | 3367      |
| first_fix_latency       | 59296 |      0.0195767 | -1341         | 273        | 3367      |
| fdfixdur                | 60480 |      0         |     0         |   0        | 2239      |
| ftfixdur                | 60480 |      0         |     0         | 209        | 3790      |
| final_target_dwell_time | 60480 |      0         |     0         | 427        | 4457      |
| snfix                   | 60480 |      0         |     0         |   2        |   19      |

## QC after cleaning (sentinel masking)
| column                  |     n |   missing_frac |       min |     median |       max |
|:------------------------|------:|---------------:|----------:|-----------:|----------:|
| rt                      | 60480 |      0         | 0.0250153 |   0.974244 |    4.0051 |
| tar_latency             | 50494 |      0.165112  | 0         | 387        | 3963      |
| dist_latency            | 15478 |      0.744081  | 0         | 251        | 3367      |
| first_fix_latency       | 58592 |      0.0312169 | 0         | 274        | 3367      |
| fdfixdur                | 30120 |      0.501984  | 0         |   0        | 2239      |
| ftfixdur                | 60480 |      0         | 0         | 209        | 3790      |
| final_target_dwell_time | 60480 |      0         | 0         | 427        | 4457      |
| snfix                   | 60480 |      0         | 0         |   2        |   19      |
