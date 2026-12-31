"""External-format ids: the ONE place where names chosen by other projects appear (DIR-1203-7).

GGUF `general.architecture` and `tokenizer.ggml.pre` ids, HF `architectures` / `model_type` strings and the config traits a
`model_type` implies without spelling them out. Every backend reads them here, once, at config / tokenizer read time; the
engine past that point sees mechanisms (tensors, config keys), never a model name.
  gguf_arch: GGUF general.architecture -> HF names / model_type / config.json, and the tokenizer files a bare GGUF stands in for.
  gguf_pre: tokenizer.ggml.pre -> llama.cpp pre-tokenizer (split regexes, ignore_merges, BOS), generated from llama.cpp."""
