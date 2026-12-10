import json, sys
f = sys.argv[1]; d = json.load(open(f))
for k in sys.argv[2:-1] if len(sys.argv) > 3 else sys.argv[2:]:
    d = d[k]
lim = int(sys.argv[-1]) if len(sys.argv) > 3 and sys.argv[-1].isdigit() else 8000
s = json.dumps(d, indent=1)
import re
s = re.sub(r'\[\s+([-\d.e]+),\s+([-\d.e]+),\s+([-\d.e]+)\s+\]', r'[\1, \2, \3]', s)
print(s[:lim])
