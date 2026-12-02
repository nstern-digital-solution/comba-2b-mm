"""mmcodec -- unified multimodal token codec (text / image / audio / video).

    from mmcodec import MMSpec, UnifiedCodec, TextCodec, ImageCodec
    from mmcodec.unified import text, image, audio, video

    spec  = MMSpec()
    codec = UnifiedCodec(spec, text=TextCodec("tokenizer.json"),
                         image=ImageCodec.from_pretrained())
    ids = codec.encode_document([text("a cat "), image(x, k=256), text(" sitting")])
"""
from .spec import MMSpec
from .text import TextCodec
from .image import ImageCodec
from .audio import AudioCodec, AudioConfig
from .video import VideoInterleaver, VideoConfig
from .unified import UnifiedCodec, text, image, audio, video
from .highlevel import MMTokenizer
from . import document

__all__ = [
    "MMSpec", "UnifiedCodec", "MMTokenizer", "TextCodec", "ImageCodec",
    "AudioCodec", "AudioConfig", "VideoInterleaver", "VideoConfig",
    "document", "text", "image", "audio", "video",
]
__version__ = "0.1.0"
