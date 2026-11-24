# bison-1 runtime: the elephant-1 image (qev prompts and answer assembly, torch 2.8 + CUDA 12.8) plus the transformers
# release bison-1 was saved with (transformers_version in its config.json). Build elephant-1:local first, in
# C:\Users\USER\elephant-1.
FROM elephant-1:local
RUN pip install -q "transformers==5.22.2"
