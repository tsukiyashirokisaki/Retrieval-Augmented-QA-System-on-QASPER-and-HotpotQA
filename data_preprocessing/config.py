
# Tokenizer used to count tokens and split paper text
TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Target number of tokens per chunk
TARGET_TOKENS = 256

# Maximum allowed number of tokens per chunk
MAX_TOKENS = 384

# Number of overlapping tokens between consecutive chunks when splitting long paragraphs
OVERLAP_TOKENS = 48
