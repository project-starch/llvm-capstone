import sys, random
src, dst = sys.argv[1], sys.argv[2]
random.seed(7)
out, n = [], 0
inblock = False
for ln in open(src, 'rb').read().decode(errors='replace').split('\n'):
    if '@@TICKLOG-BEGIN' in ln: inblock = True
    hit = ln.startswith(('@@SPEC-END', '@@B5-OUT', '@@B5-CHECK', '@@SPEC-STAGE')) or (inblock and len(ln) > 40 and random.random() < 0.02)
    if '@@TICKLOG-END' in ln: inblock = False
    if hit and len(ln) > 12:
        k = random.randrange(3, len(ln) - 2)
        frag = random.choice(['TRAPTEST: tick 5212.96\n', '[ 4321.123456] sublet: fault cause=7 pc=0x1234\n'])
        ln = ln[:k] + frag + ln[k:]; n += 1
    out.append(ln)
open(dst, 'w').write('\n'.join(out))
print('spliced', n, 'lines', file=sys.stderr)
