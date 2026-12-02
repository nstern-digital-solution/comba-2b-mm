"""Text codec: thin wrapper over the HuggingFace `tokenizers` file.

Text ids are already the base of the unified space (offset 0), so the unified
layer inserts NO offset and NO delimiters for text -- it is the connective
tissue between embedded media blocks.
"""
from __future__ import annotations


class TextCodec:
    name = "text"

    def __init__(self, tokenizer_json: str = "tokenizer.json"):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tokenizer_json)
        self.codebook_size = self.tok.get_vocab_size()

    def encode(self, text: str) -> list[int]:
        """str -> token ids (already in unified base space)."""
        return self.tok.encode(text).ids

    def decode(self, ids) -> str:
        """token ids (unified base space) -> str."""
        return self.tok.decode(list(ids))
