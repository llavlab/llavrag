"""llavRAG local: self-hosted multi-hop retrieval. A 4B evidence judge scores every candidate passage over three rounds
that follow the evidence found so far (keyword + dense retrieval; retrieval core llavrag.core, "llav-retrieve" v0.3).

    from llavrag import Searcher, build_index
    build_index(["./docs"], index="default")
    s = Searcher.open("default")
    print(s.search("Who approves travel for the team that runs Project Kestrel?", top_k=5)["results"][0])
"""
__version__ = "0.3.0"

__all__ = ["Searcher", "build_index", "__version__"]


def __getattr__(name):  # keep `import llavrag` light: models load only when used
    if name == "Searcher":
        from .engine import Searcher
        return Searcher
    if name == "build_index":
        from .api import build_index
        return build_index
    raise AttributeError(name)
