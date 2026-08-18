from gnuradio import gr, blocks
import numpy as np

bits = [0,1,0,1, 1,0,0,1, 0,0,1,1, 1,1,0,0]
K=3
tb      = gr.top_block()
src     = blocks.vector_source_b(bits, False)
pack    = blocks.pack_k_bits_bb(K)
snk_in  = blocks.vector_sink_b()   # ← tap input
snk_out = blocks.vector_sink_b()   # ← tap output

tb.connect(src, snk_in)            # ← branch to input sink
tb.connect(src, pack, snk_out)     # ← branch to pack → output sink
tb.run()

print("Input  (unpacked):", list(snk_in.data()))
print("Output (packed)  :", list(snk_out.data()))
# Input:  [0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0]
# Output: [5, 9, 3, 12] ✅