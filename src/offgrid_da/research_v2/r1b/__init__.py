"""Research V2 · R1b — three-source REAL/META observation attribution on the frozen A0 base (plan
``docs/RESEARCH_V2_R1B_OBSERVATION_ATTRIBUTION_PLAN.md`` @ ``94ed52b``).

Sub-modules: ``common`` (run root, frozen references, states, budget), ``binding`` (the signed read gate of this round), ``obs`` (token
construction from the V1.0.1 three-source views), ``data`` (train / validation / held-out datasets, observation statistics), ``model``
(query-aligned sparse observation increment), ``train`` (paired trainer), ``score`` (B4 paired scoring, bootstrap, held-out evaluator).
"""
