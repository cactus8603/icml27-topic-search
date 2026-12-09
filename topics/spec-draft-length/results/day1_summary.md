# spec-draft-length static sweep — mechanical summary

verdict: **GRAY** (provisional) (P1 Q4_K_M holds=False, P2=False, KILL=False, H=False)
timing unreliable flag: True (median rep spread 0.225); contaminated runs 73/112
sensitivity (exclude contaminated runs): verdict GRAY

| setting | task | best k | default regret | legacy regret | best adaptive regret | k* regret | H | acc_len@best |
|---|---|---|---|---|---|---|---|---|
| llama_q4km | code | k4 | 0.112 | -0.040 | -0.059 | 0.106 | -0.067 | 4.243 |
| llama_q4km | math | k7 | 0.221 | 0.121 | 0.121 | 0.175 | 0.039 | 5.240 |
| llama_q4km | prose | k1 | 0.071 | 0.091 | 0.028 | 0.039 | 0.125 | 1.801 |
| llama_q8 | code | k7 | 0.380 | 0.101 | 0.101 | 0.145 | 0.048 | 5.962 |
| llama_q8 | math | k7 | 0.404 | 0.397 | 0.272 | 0.296 | -0.216 | 5.429 |
| llama_q8 | prose | k7 | 0.040 | 0.175 | 0.096 | 0.099 | 0.012 | 3.945 |
| qwen_q4km | code | k10 | 0.235 | 0.289 | 0.289 | 0.324 | -0.012 | 7.548 |
| qwen_q4km | math | k10 | 0.244 | 0.204 | 0.204 | 0.268 | 0.073 | 6.650 |
| qwen_q4km | prose | k1 | 0.144 | 0.342 | 0.342 | 0.335 | 0.046 | 1.674 |
| qwen_q8 | code | k10 | 0.336 | 0.304 | 0.112 | 0.189 | 0.040 | 7.747 |
| qwen_q8 | math | k8 | 0.147 | 0.271 | 0.016 | 0.139 | -0.018 | 6.436 |
| qwen_q8 | prose | k4 | 0.114 | 0.125 | 0.029 | 0.009 | -0.030 | 2.753 |

lossless (fraction of items identical to no-spec output):
```
{
 "llama_q4km|k1": 1.0,
 "llama_q4km|k10": 0.4666666666666667,
 "llama_q4km|k2": 0.37777777777777777,
 "llama_q4km|k3": 0.4444444444444444,
 "llama_q4km|k4": 0.4444444444444444,
 "llama_q4km|k5": 0.4444444444444444,
 "llama_q4km|k6": 0.4444444444444444,
 "llama_q4km|k7": 0.4444444444444444,
 "llama_q4km|k8": 0.4666666666666667,
 "llama_q4km|k9": 0.4444444444444444,
 "llama_q4km|pmin50_n16": 0.4444444444444444,
 "llama_q4km|pmin75_n16": 0.4444444444444444,
 "llama_q4km|pmin90_n16": 0.4222222222222222,
 "llama_q8|k1": 1.0,
 "llama_q8|k10": 0.4888888888888889,
 "llama_q8|k2": 0.5777777777777777,
 "llama_q8|k3": 0.5777777777777777,
 "llama_q8|k4": 0.5333333333333333,
 "llama_q8|k5": 0.5333333333333333,
 "llama_q8|k6": 0.5333333333333333,
 "llama_q8|k7": 0.5333333333333333,
 "llama_q8|k8": 0.4888888888888889,
 "llama_q8|k9": 0.4888888888888889,
 "llama_q8|pmin50_n16": 0.5777777777777777,
 "llama_q8|pmin75_n16": 0.4666666666666667,
 "llama_q8|pmin90_n16": 0.4888888888888889,
 "qwen_q4km|k1": 0.5555555555555556,
 "qwen_q4km|k10": 0.4222222222222222,
 "qwen_q4km|k2": 0.5555555555555556,
 "qwen_q4km|k3": 0.5111111111111111,
 "qwen_q4km|k4": 0.5333333333333333,
 "qwen_q4km|k5": 0.5333333333333333,
 "qwen_q4km|k6": 0.5333333333333333,
 "qwen_q4km|k7": 0.5333333333333333,
 "qwen_q4km|k8": 0.4,
 "qwen_q4km|k9": 0.4222222222222222,
 "qwen_q4km|pmin50_n16": 0.5555555555555556,
 "qwen_q4km|pmin75_n16": 0.4444444444444444,
 "qwen_q4km|pmin90_n16": 0.5777777777777777,
 "qwen_q8|k1": 0.5111111111111111,
 "qwen_q8|k10": 0.5111111111111111,
 "qwen_q8|k2": 0.4666666666666667,
 "qwen_q8|k3": 0.4666666666666667,
 "qwen_q8|k4": 0.5111111111111111,
 "qwen_q8|k5": 0.5111111111111111,
 "qwen_q8|k6": 0.5111111111111111,
 "qwen_q8|k7": 0.5111111111111111,
 "qwen_q8|k8": 0.5111111111111111,
 "qwen_q8|k9": 0.5111111111111111,
 "qwen_q8|pmin50_n16": 0.4666666666666667,
 "qwen_q8|pmin75_n16": 0.5111111111111111,
 "qwen_q8|pmin90_n16": 0.4222222222222222
}
```
