# Eye-tracking QC report

- n_raw (after subject exclusion): 60480
- n_after_base_filters (correct + outlier==0 + dist_rep<=max): 54041
- n_subjects: 21

## QC before cleaning
| column                  |     n |   missing_frac |             min |     median |       max |
|:------------------------|------:|---------------:|----------------:|-----------:|----------:|
| rt                      | 60480 |      0         |       0.0250153 |   0.974244 |    4.0051 |
| tar_latency             | 47406 |      0.216171  |  -82956         | 418        | 3963      |
| dist_latency            | 13299 |      0.780109  |   -7981         | 263        | 3367      |
| first_fix_latency       | 57204 |      0.0541667 | -117242         | 282        | 3367      |
| fdfixdur                | 60480 |      0         |       0         |   0        | 2239      |
| ftfixdur                | 60480 |      0         |       0         | 209        | 3790      |
| final_target_dwell_time | 58533 |      0.0321925 |       0         | 465        | 4653      |
| snfix                   | 60480 |      0         |       0         |   3        |   19      |

## QC after cleaning (sentinel masking)
| column                  |     n |   missing_frac |       min |     median |       max |
|:------------------------|------:|---------------:|----------:|-----------:|----------:|
| rt                      | 60480 |      0         | 0.0250153 |   0.974244 |    4.0051 |
| tar_latency             | 47231 |      0.219064  | 0         | 419        | 3963      |
| dist_latency            | 13225 |      0.781333  | 0         | 263        | 3367      |
| first_fix_latency       | 56262 |      0.0697421 | 0         | 283        | 3367      |
| fdfixdur                | 30120 |      0.501984  | 0         |   0        | 2239      |
| ftfixdur                | 60480 |      0         | 0         | 209        | 3790      |
| final_target_dwell_time | 58533 |      0.0321925 | 0         | 465        | 4653      |
| snfix                   | 60480 |      0         | 0         |   3        |   19      |
