"""Label-noise audit (RQ5): find wrong-person photos before any accuracy claim.

``audit``   embeddings -> per-identity clusters, flags, cross-identity pairs
``qa``      how many of the reviewers' identity complaints the audit finds
``review``  the blinded review queue and the owner's decisions
``clean``   exclusions from flags + decisions -> raw and clean protocol lists

Every output of this package is either private (``noise/``, ``review/`` in the
private folder) or an aggregate over at least 10 people.
"""
