from gnuradio import gr, blocks, digital
import mapper
import numpy as np

# ════════════════════════════════════════════
# 1. constellation_16qam()
# ════════════════════════════════════════════
c1   = digital.constellation_16qam().base()
pts1 = np.array(c1.points(), dtype=np.complex64)

# ════════════════════════════════════════════
# 2. constellation_calcdist with pts_raw
# ════════════════════════════════════════════
pts_raw = [
    ( 1-3j), ( 1-1j), ( 1+3j), ( 1+1j),
    ( 3-3j), ( 3-1j), ( 3+3j), ( 3+1j),
    (-1-3j), (-1-1j), (-1+3j), (-1+1j),
    (-3-3j), (-3-1j), (-3+3j), (-3+1j),
]
c2   = digital.constellation_calcdist(pts_raw, [], 4, 1).base()
pts2 = np.array(c2.points(), dtype=np.complex64)

# ════════════════════════════════════════════
# 3. mapper.mapper — run all 16 patterns
# ════════════════════════════════════════════
symvals = [2,6,14,10,3,7,15,11,1,5,13,9,0,4,12,8]

# all 16 bit patterns as unpacked bits (MSB first)
all_bits = []
for sym in range(16):
    for bit in range(3, -1, -1):
        all_bits.append((sym >> bit) & 1)
#print("all_bits:", all_bits)
tb  = gr.top_block()
src = blocks.vector_source_b(all_bits, False)
mod = mapper.mapper(mapper.QAM16, symvals)
snk = blocks.vector_sink_c()
tb.connect(src, mod, snk)
tb.run()

pts3 = np.array(snk.data(), dtype=np.complex64)  # unnormalized
pts3_norm = pts3 / np.sqrt(np.mean(np.abs(pts3)**2))  # normalize for comparison

# ════════════════════════════════════════════
# print all three side by side
# ════════════════════════════════════════════
print("=" * 85)
print(f"{'bit':>4}  {'pattern':>8}  "
      f"{'constellation_16qam':>22}  "
      f"{'calcdist(pts_raw)':>22}  "
      f"{'mapper(raw)':>14}  "
      f"{'mapper(norm)':>22}")
print("=" * 85)
for i in range(16):
    print(f"  {i:2d}  ({i:04b})  "
          f"  {pts1[i].real:>+7.4f}{pts1[i].imag:>+7.4f}j  "
          f"  {pts2[i].real:>+7.4f}{pts2[i].imag:>+7.4f}j  "
          f"  {pts3[i].real:>+6.2f}{pts3[i].imag:>+6.2f}j  "
          f"  {pts3_norm[i].real:>+7.4f}{pts3_norm[i].imag:>+7.4f}j")

# ════════════════════════════════════════════
# power comparison
# ════════════════════════════════════════════
print("=" * 85)
print(f"\n--- Power ---")
print(f"  constellation_16qam  mean power : {np.mean(np.abs(pts1)**2):.4f}  (should be 1.0)")
print(f"  calcdist(pts_raw)    mean power : {np.mean(np.abs(pts2)**2):.4f}  (should be 1.0)")
print(f"  mapper (raw)         mean power : {np.mean(np.abs(pts3)**2):.4f}  (should be 10.0)")
print(f"  mapper (normalized)  mean power : {np.mean(np.abs(pts3_norm)**2):.4f}  (should be 1.0)")

# ════════════════════════════════════════════
# equality checks
# ════════════════════════════════════════════
print(f"\n--- Equality (atol=1e-4) ---")
print(f"  c16qam == calcdist(pts_raw)  : {np.allclose(pts1, pts2, atol=1e-4)}")
print(f"  c16qam == mapper(norm)       : {np.allclose(pts1, pts3_norm, atol=1e-4)}")
print(f"  calcdist == mapper(norm)     : {np.allclose(pts2, pts3_norm, atol=1e-4)}")

# ════════════════════════════════════════════
# sorted comparison (ignore ordering)
# ════════════════════════════════════════════
def sort_pts(pts):
    return sorted(pts, key=lambda p: (round(p.real, 3), round(p.imag, 3)))

s1 = sort_pts(pts1)
s2 = sort_pts(pts2)
s3 = sort_pts(pts3_norm)

print(f"\n--- Equality ignoring ordering (atol=1e-4) ---")
print(f"  c16qam == calcdist(pts_raw)  : {np.allclose(s1, s2, atol=1e-4)}")
print(f"  c16qam == mapper(norm)       : {np.allclose(s1, s3, atol=1e-4)}")
print(f"  calcdist == mapper(norm)     : {np.allclose(s2, s3, atol=1e-4)}")

# ════════════════════════════════════════════
# scale comparison
# ════════════════════════════════════════════
print(f"\n--- Scales ---")
print(f"  constellation_16qam scale : {1/pts1[pts1.real>0][0].real * 1:.4f}  (should be √10={np.sqrt(10):.4f})")
print(f"  calcdist scale            : {1/pts2[pts2.real>0][0].real * 1:.4f}")
print(f"  mapper raw scale          : {np.sqrt(np.mean(np.abs(pts3)**2)):.4f}")