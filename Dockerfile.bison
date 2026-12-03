# bison-1 local dev runtime: the elephant-1 image (qev prompts and answer assembly, torch 2.8 + CUDA 12.8) plus the
# transformers release bison-1 was saved with (transformers_version in its config.json).
# For standalone production serving (no elephant-1:local required), use Dockerfile.g6e instead.
FROM elephant-1:local
RUN pip install -q "transformers==5.22.2"
