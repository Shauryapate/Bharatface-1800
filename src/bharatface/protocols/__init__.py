"""Evaluation protocols P1-P3 (research plan, "Data protocols").

A protocol is a frozen list of *images* and their roles in a comparison. It is
deliberately independent of any model or detector: every pipeline is scored on
exactly the same attempts, and an image a pipeline could not detect or embed
counts against that pipeline as a failure to acquire, instead of silently
shrinking its test set.
"""
