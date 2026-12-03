"""bison-1: a 31B multimodal decision model served from one GPU.

    bison.engine     the streamed forward (StreamModel) and qev's decide() over it (StreamDecisionEngine)
    bison.kernels    the CUDA kernels of bison/kernels/bison.cu, loaded through ctypes
    bison.attn       the Triton attention kernels
    bison.quant      the quantizer and artifact builder
    bison.artifact   the artifact manager (cache check, pull, build) the weights init container runs
    bison.manifest   MANIFEST.json and .READY, shared by the two above
    bison.server     the HTTP server (python -m bison.server)
    bison.client     a standard-library client

Importing `bison` itself imports nothing heavy; torch is loaded by the modules that need a GPU.
"""

__version__ = "1.0.0"
