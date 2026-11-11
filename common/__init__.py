"""Shared harness for Sentinel-lexsi.

Import-light on purpose: pure-logic modules (stats, judges, records, attacks,
config) have no torch dependency, so model-mocked tests and the Hugging Face
Space run without the heavy stack. Model loading lives in ``common.model`` and
imports torch/transformers lazily.
"""
