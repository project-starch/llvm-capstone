import hashlib, struct, sys
# Print the sha256[:16] of the single flattened device tree inside a firmware payload; exit 1 if there is not exactly one.
d = open(sys.argv[1], 'rb').read(); out = []; i = d.find(b'\xd0\x0d\xfe\xed')
while i >= 0:
    sz = struct.unpack('>I', d[i+4:i+8])[0]
    if 0x400 < sz < 0x100000:
        out.append(hashlib.sha256(d[i:i+sz]).hexdigest()[:16])
    i = d.find(b'\xd0\x0d\xfe\xed', i + 4)
if len(out) != 1:
    print('DTB count %d in %s' % (len(out), sys.argv[1])); sys.exit(1)
print(out[0])
