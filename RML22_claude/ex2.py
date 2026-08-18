from gnuradio import gr, blocks

class PackExampleBlock(gr.top_block):
    def __init__(self):
        super().__init__()
        
        # 1. Unpacked input: 8 separate bytes, each storing a single bit (1 or 0)
        # Binary sequence: 1 0 1 0 1 0 1 1 
        # When packed (MSB first), this is binary 10101011, which is 171 in decimal.
        self.unpacked_data = [0,1,0,1, 1,0,0,1, 0,0,1,1, 1,1,0,0]
        
        # 2. Define the blocks
        self.src = blocks.vector_source_b(self.unpacked_data)
        
        # Extract 1 bit per input byte, fill an 8-bit output byte (MSB first)
        self.pack = blocks.unpacked_to_packed_bb(2, gr.GR_MSB_FIRST)
        
        self.sink = blocks.vector_sink_b()
        
        # 3. Connect the flowgraph
        self.connect(self.src, self.pack, self.sink)

if __name__ == '__main__':
    tb = PackExampleBlock()
    tb.run()
    
    # 4. View the result
    print(f"Unpacked Input (8 bytes): {tb.unpacked_data}")
    print(f"Packed Output  (1 byte) : {tb.sink.data()}")