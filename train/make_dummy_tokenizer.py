"""Build the dummy tokenizer flame needs when training on pretokenized .bin shards.

flame only reads eos / bos ids from it (eos = 0, bos = 9); the data is already token ids.
Extracted unchanged from the on-pod bootstrap used for the long-context phase (setup_instance.sh, step 4).

    python make_dummy_tokenizer.py $WORK/tokenizers/mm_dummy
"""
import sys

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

out = sys.argv[1]
tok = Tokenizer(WordLevel(vocab={f"<{i}>": i for i in range(256)}, unk_token="<0>"))
w = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<0>", pad_token="<1>",
                            unk_token="<0>", bos_token="<9>")
w.save_pretrained(out)
assert w.eos_token_id == 0 and w.bos_token_id == 9, "dummy tokenizer ids wrong"
print("tokenizer OK: eos=0 bos=9")
