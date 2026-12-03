"""Test setup: lets the tests run without a paid API key, Qdrant, or downloaded models.

If dspy / qdrant_client / sentence_transformers / dotenv are not installed (for example on a CI
machine), light stand-ins are registered so feedback_agent.py can be imported. When the real
libraries are installed they are used as-is; the tests never call an LLM or Qdrant either way,
because every LLM step and every database call is replaced by a fake in the tests.
"""
import importlib
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _missing(name):
    try:
        importlib.import_module(name)
        return False
    except Exception:
        return True


if _missing("dspy"):
    dspy = types.ModuleType("dspy")

    class Signature:  # noqa: D401 - minimal stand-in
        pass

    dspy.Signature = Signature
    dspy.InputField = lambda **kw: None
    dspy.OutputField = lambda **kw: None
    dspy.LM = lambda *a, **kw: None
    dspy.configure = lambda **kw: None
    dspy.Predict = lambda sig: None
    dspy.ChainOfThought = lambda sig: None
    sys.modules["dspy"] = dspy

if _missing("qdrant_client"):
    qc = types.ModuleType("qdrant_client")
    qc.QdrantClient = object
    models = types.ModuleType("qdrant_client.models")
    for n in ["FieldCondition", "Filter", "MatchValue", "Range", "Distance", "PointStruct", "VectorParams"]:
        setattr(models, n, lambda *a, **kw: None)
    sys.modules["qdrant_client"] = qc
    sys.modules["qdrant_client.models"] = models

if _missing("sentence_transformers"):
    st = types.ModuleType("sentence_transformers")
    st.SentenceTransformer = object
    sys.modules["sentence_transformers"] = st

if _missing("dotenv"):
    de = types.ModuleType("dotenv")
    de.load_dotenv = lambda *a, **kw: None
    sys.modules["dotenv"] = de
