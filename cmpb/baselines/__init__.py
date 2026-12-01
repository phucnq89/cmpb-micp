"""Re-implemented baselines used in the comparative experiment (E8).

zero_wm.DwtDctHash   classical zero-watermarking: transform-domain perceptual hash (DWT-DCT sign bits)
zero_wm.DeepDctHash  deep-feature zero-watermarking: pre-trained VGG19 features + DCT sign bits
roni_embed           region-based embedding: the watermark is embedded in the RONI, the ROI is left intact

All baselines use the same watermarks, the same chaotic scrambling and the same attack suite
as the proposed framework.
"""
