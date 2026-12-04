"""Hybrid learning controller (Phase 4): decides what experience is stored, rejected, turned
into skills or used for parameter updates, and reviews every update (consolidate or roll back).

``controller`` and ``decisions`` depend only on the experience and knowledge systems; the
engine-specific part is a ``Learner`` (``neural_learner`` for the Neural Research Engine).
"""
