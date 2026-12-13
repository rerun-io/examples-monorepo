"""Read interleaved framesets (cams_in_file x w*h) from stdin, write cam0 only."""
import sys
n_cams, size, n = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
out = open(sys.argv[4], "wb")
inp = sys.stdin.buffer
for i in range(n):
    buf = inp.read(n_cams * size)
    if len(buf) < n_cams * size:
        break
    out.write(buf[:size])
print("framesets", i + 1)
