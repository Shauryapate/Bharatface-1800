"""Metrics: verification, identification and the identity bootstrap.

Conventions used everywhere (ISO/IEC 19795-1 terms):

* A comparison **matches** when its score is **at or above** the threshold.
* **FMR** (false match rate): share of impostor comparisons that match.
* **FNMR** (false non-match rate): share of genuine comparisons that do not.
* **FNMR at FMR = x** uses the *most permissive* threshold whose FMR is still
  at most x (ties in the impostor scores are never split).
* A rate at FMR = x is **estimable** only when at least 10 false matches are
  expected there (x times the number of impostor comparisons >= 10); otherwise
  it is reported as not estimable (research plan).
"""
