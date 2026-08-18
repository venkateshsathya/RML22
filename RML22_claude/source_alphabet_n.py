#!/usr/bin/env python
from gnuradio import gr, blocks
#import mediatools
import numpy as np

class source_alphabet(gr.hier_block2):
    def __init__(self, dtype="discrete", limit=10000, seed=0):
        if(dtype == "discrete"):
            #print(dtype)
            gr.hier_block2.__init__(self, "source_alphabet",
                gr.io_signature(0,0,0),
                gr.io_signature(1,1,gr.sizeof_char))
            # np.random.seed(seed)
            # #self.analog_random_source_x_0 = blocks.vector_source_b(list(map(int, numpy.random.randint(0, 256, 10000))), True)
            # #rand_bits = np.random.randint(2, size=limit)
            # rand_bits =list(map(int, np.random.randint(0, 256, 10000)))
            # #last = blocks.vector_source_b(rand_bits, False, 1, [])
            # last = blocks.vector_source_b(rand_bits, True, 1, [])
            # self.limit = blocks.head(gr.sizeof_char, limit)
            np.random.seed(seed)
            rand_bytes = np.random.randint(0, 256, limit).astype(np.uint8)
            last = blocks.vector_source_b(
                list(map(int, rand_bytes)),
                False, 1, []
            )
            self.limit = blocks.head(gr.sizeof_char, limit)

        else:   # "type_continuous"
            gr.hier_block2.__init__(self, "source_alphabet",
                gr.io_signature(0,0,0),
                gr.io_signature(1,1,gr.sizeof_float))
            self.src = blocks.wavfile_source('Podcast.wav', False)
            self.limit = blocks.head(gr.sizeof_float, limit)
            last = self.src
        if dtype=="discrete":   
            self.connect(last, self.limit, self)
        else:
            self.connect(last, self)


# if __name__ == "__main__":
#     print("QA...")
#     tb = gr.top_block()
#     #src = source_alphabet("continuous", 1000)
#     src = source_alphabet("discrete", 1000)
#     snk = blocks.vector_sink_f()
#     tb.connect(src,snk)
#     tb.run()
#     data = np.array(snk.data(), dtype=np.complex64)
#     print(data[0:10])

import matplotlib.pyplot as plt
if __name__ == "__main__":
    tb = gr.top_block()

    #dtype = "continuous"      # or "continuous" "discrete"
    dtype = "discrete"      # or "continuous" "discrete"
    limit = 1000

    src = source_alphabet(dtype, limit)

    if dtype == "discrete":
        snk = blocks.vector_sink_b()          # char / uint8
    else:
        snk = blocks.vector_sink_f()          # float32

    tb.connect(src, snk)
    tb.run()

    if dtype == "discrete":
        data = np.array(snk.data(), dtype=np.uint8)
    else:
        data = np.array(snk.data(), dtype=np.float32)

    print(data[:10])
    print("Data length:", len(data))

     # -----------------
    # 📈 Plotting
    # -----------------
    plt.figure(figsize=(8, 3))
    k=11000
    if dtype == "discrete":
        #plt.stem(data[:50], use_line_collection=True)
        plt.stem(data[:50])
        plt.title("Discrete Alphabet Source (first 50 symbols)")
        plt.ylabel("Symbol value")
    else:
        plt.plot(data[k:k+1000])
        plt.title("Continuous Source (first 500 samples)")
        plt.ylabel("Amplitude")

    plt.xlabel("Sample index")
    plt.grid(True)
    plt.tight_layout()
    plt.show()